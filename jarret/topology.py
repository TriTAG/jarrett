"""Road Topology normalization: cleans map-matched paths, terminals, roundabouts, and corridors."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations, groupby

import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .util import getDirection

CanonicalEdge = tuple[int, int, int]

# Two traces of the same street section in one GTFS shape reuse the feed's own street geometry,
# so they agree far more closely than this (metres); separate streets never do.
_REPLAY_MATCH_TOL_M = 1.0
# A replay jumps straight back over the section it repeats, so the jump is nearly as long as the
# section. The straight closing side of a loop driven twice is a smaller share of its lap.
_REPLAY_MIN_JUMP_RATIO = 0.6


def canonical_edge(u: int, v: int, key: int = 0) -> CanonicalEdge:
    """Return the canonical undirected edge key ``(min(u, v), max(u, v), key)``."""
    return (u, v, key) if u <= v else (v, u, key)


def directed_orientation(u: int, v: int) -> int:
    """Return ``+1`` when ``(u, v)`` aligns with canonical ``(min, max)`` order, else ``-1``."""
    return 1 if u <= v else -1


def _dedup_lineage_targets(
    targets: Sequence[tuple[CanonicalEdge, int]],
) -> tuple[tuple[CanonicalEdge, int], ...]:
    seen: set[CanonicalEdge] = set()
    out: list[tuple[CanonicalEdge, int]] = []
    for edge, ori in targets:
        if edge not in seen:
            seen.add(edge)
            out.append((edge, ori))
    return tuple(out)


class EdgeLineage:
    """Composable mapping from original canonical edges to post-normalization edges."""

    def __init__(
        self,
        mapping: Mapping[CanonicalEdge, Sequence[tuple[CanonicalEdge, int]]] | None = None,
    ) -> None:
        self._mapping: dict[CanonicalEdge, tuple[tuple[CanonicalEdge, int], ...]] = {}
        self._reverse: dict[CanonicalEdge, set[CanonicalEdge]] = {}
        if mapping is not None:
            for edge, targets in mapping.items():
                self._set_entry(edge, _dedup_lineage_targets(targets))

    def _set_entry(
        self,
        orig: CanonicalEdge,
        targets: tuple[tuple[CanonicalEdge, int], ...],
    ) -> None:
        old = self._mapping.get(orig)
        if old:
            for cur, _ in old:
                owners = self._reverse.get(cur)
                if owners is not None:
                    owners.discard(orig)
                    if not owners:
                        del self._reverse[cur]
        self._mapping[orig] = targets
        for cur, _ in targets:
            self._reverse.setdefault(cur, set()).add(orig)

    def resolve(self, edge: CanonicalEdge) -> tuple[tuple[CanonicalEdge, int], ...] | None:
        """Return replacement ``(new_edge, rel_orientation)`` entries, ``()`` if deleted, or ``None`` if untouched."""
        return self._mapping.get(edge)

    @property
    def mapping(self) -> dict[CanonicalEdge, tuple[tuple[CanonicalEdge, int], ...]]:
        """Return a shallow copy of the lineage dictionary."""
        return dict(self._mapping)

    def compose_step(
        self,
        step: Mapping[CanonicalEdge, Sequence[tuple[CanonicalEdge, int]]],
    ) -> None:
        """Compose one graph rewrite *step* onto this lineage in place."""
        if not step:
            return
        normalized = {
            edge: _dedup_lineage_targets(targets) for edge, targets in step.items()
        }
        affected_origs: set[CanonicalEdge] = set()
        for cur in normalized:
            owners = self._reverse.get(cur)
            if owners:
                affected_origs.update(owners)
        for orig in affected_origs:
            targets = self._mapping[orig]
            expanded: list[tuple[CanonicalEdge, int]] = []
            for cur, ori in targets:
                if cur in normalized:
                    for nxt, nxt_ori in normalized[cur]:
                        expanded.append((nxt, ori * nxt_ori))
                else:
                    expanded.append((cur, ori))
            self._set_entry(orig, _dedup_lineage_targets(expanded))
        for edge, targets in normalized.items():
            if edge not in self._mapping:
                self._set_entry(edge, targets)


def _build_shape_to_routes(schedule) -> dict[str, set[str]]:
    """Map GTFS shape_id strings to the set of route_id strings using each shape."""
    shape_to_routes: dict[str, set[str]] = {}
    if (
        schedule is not None
        and getattr(schedule, "trips", None) is not None
        and not schedule.trips.empty
    ):
        trips = schedule.trips[["shape_id", "route_id"]].dropna().drop_duplicates()
        for row in trips.itertuples(index=False):
            shape_to_routes.setdefault(str(row.shape_id), set()).add(str(row.route_id))
    return shape_to_routes


def _build_undirected_road_graph(G, *, with_geometry: bool = False) -> nx.Graph:
    """Build an undirected weighted simple graph from non-terminal edges of *G*."""
    U = nx.Graph()
    for u, v, k, d in G.edges(keys=True, data=True):
        if d.get("terminal"):
            continue
        if with_geometry:
            if u >= v:
                continue
            length = float(d["geom"].length)
            if not U.has_edge(u, v) or length < U[u][v]["length"]:
                U.add_edge(u, v, key=k, geom=d["geom"], length=length, routes=set())
        else:
            if u > v:
                continue
            length = d["geom"].length
            if not U.has_edge(u, v) or length < U[u][v]["length"]:
                U.add_edge(u, v, length=length)
    return U


def _find_replayed_section(coords) -> tuple[int, int] | None:
    """Return ``(j, k)`` where ``coords[j:k + 1]`` retraces the section just before it, if any."""

    visits: dict[tuple[float, ...], list[int]] = {}
    for n, c in enumerate(coords):
        visits.setdefault(c, []).append(n)

    for j in range(2, len(coords) - 1):
        section_end, restart = coords[j - 1], coords[j]
        i = max((n for n in visits[restart] if n < j - 1), default=None)
        k = min((n for n in visits[section_end] if n > j), default=None)
        if i is None or k is None:
            continue
        section = LineString(coords[i:j])
        if math.dist(section_end, restart) < _REPLAY_MIN_JUMP_RATIO * section.length:
            continue
        if section.hausdorff_distance(LineString(coords[j : k + 1])) <= _REPLAY_MATCH_TOL_M:
            return j, k
    return None


def removeReplayedSections(linestrings):
    """Drop street sections that a GTFS shape traces twice in a row.

    GTFS exporters occasionally emit one inter-stop section twice: the shape reaches the end of
    the section, jumps straight back to its start, and follows it again. The jump is not a street,
    and drawing it splits the route in two. Keep the first trace and continue from its end.
    """
    cleaned = {}
    for sid, ls in linestrings.items():
        coords = [c for c, _ in groupby(ls.coords)]
        found = False
        while (replay := _find_replayed_section(coords)) is not None:
            j, k = replay
            del coords[j : k + 1]
            found = True
        cleaned[sid] = LineString(coords) if found else ls
    return cleaned


def pruneShapeEndDefects(
    linestrings,
    minJumpLength=250.0,
    maxTailLength=250.0,
    endpointTolerance=30.0,
    minDeviation=50.0,
):
    """Trim defective straight-line shortcut jumps near the start or end of GTFS shapes.

    GTFS exporters occasionally fail to snap the first or last inter-stop segment of a
    shape to the street network and emit a single straight-line chord directly between
    two stops.  Such a chord has both endpoints on the existing transit network (within
    *endpointTolerance* metres of other shapes) while its interior cuts across empty
    space (at least *minDeviation* metres away from all other shapes) over at least
    *minJumpLength* metres within *maxTailLength* metres of a shape endpoint.
    """
    if len(linestrings) < 2:
        return dict(linestrings)

    sids = list(linestrings.keys())
    lss = [linestrings[sid] for sid in sids]
    tree = STRtree(lss)

    def _within_other(pt: Point, skip_idx: int, radius: float) -> bool:
        for cand_idx in tree.query(pt.buffer(radius)):
            j = int(cand_idx)
            if j != skip_idx and pt.distance(lss[j]) <= radius:
                return True
        return False

    cleaned = {}
    sample_ts = (0.2, 0.35, 0.5, 0.65, 0.8)

    for idx_s, sid in enumerate(sids):
        ls = lss[idx_s]
        coords = list(ls.coords)
        if len(coords) < 3:
            cleaned[sid] = ls
            continue

        clean = [coords[0]]
        for c in coords[1:]:
            if math.hypot(c[0] - clean[-1][0], c[1] - clean[-1][1]) > 1e-3:
                clean.append(c)
        if len(clean) < 3:
            cleaned[sid] = ls
            continue

        cum = [0.0]
        for i in range(len(clean) - 1):
            cum.append(
                cum[-1]
                + math.hypot(clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1])
            )
        total = cum[-1]

        def _is_defective_jump(i: int) -> bool:
            if cum[i + 1] - cum[i] < minJumpLength:
                return False
            p0, p1 = clean[i], clean[i + 1]
            if not _within_other(Point(p0), idx_s, endpointTolerance):
                return False
            if not _within_other(Point(p1), idx_s, endpointTolerance):
                return False
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            return any(
                not _within_other(Point(p0[0] + t * dx, p0[1] + t * dy), idx_s, minDeviation)
                for t in sample_ts
            )

        end_idx = len(clean)
        best_end_i = None
        for i in range(len(clean) - 2, 0, -1):
            suffix_len = total - cum[i + 1]
            if suffix_len > maxTailLength:
                break
            if suffix_len <= cum[i] and _is_defective_jump(i):
                best_end_i = i
        if best_end_i is not None and best_end_i >= 1:
            end_idx = best_end_i + 1

        start_idx = 0
        best_start_i = None
        for i in range(0, end_idx - 2):
            prefix_len = cum[i]
            if prefix_len > maxTailLength:
                break
            if prefix_len < total - cum[i + 1] and _is_defective_jump(i):
                best_start_i = i
        if best_start_i is not None and best_start_i + 1 <= end_idx - 2:
            start_idx = best_start_i + 1

        if start_idx > 0 or end_idx < len(clean):
            cleaned[sid] = LineString(clean[start_idx:end_idx])
        else:
            cleaned[sid] = ls

    return cleaned


def _dropped_end_lengths(raw_ls: LineString, clean_ls: LineString) -> tuple[float, float]:
    """Return ``(dropped_prefix_len, dropped_suffix_len)`` between *raw_ls* and *clean_ls*."""
    raw_coords = list(raw_ls.coords)
    c_start = clean_ls.coords[0]
    c_end = clean_ls.coords[-1]

    cum = [0.0]
    for i in range(len(raw_coords) - 1):
        cum.append(
            cum[-1]
            + math.hypot(
                raw_coords[i + 1][0] - raw_coords[i][0],
                raw_coords[i + 1][1] - raw_coords[i][1],
            )
        )
    total = cum[-1]

    drop_prefix = 0.0
    if math.hypot(c_start[0] - raw_coords[0][0], c_start[1] - raw_coords[0][1]) > 1e-3:
        for i, pt in enumerate(raw_coords):
            if math.hypot(pt[0] - c_start[0], pt[1] - c_start[1]) <= 1e-3:
                drop_prefix = cum[i]
                break
        else:
            drop_prefix = float(raw_ls.project(Point(c_start)))

    drop_suffix = 0.0
    if math.hypot(c_end[0] - raw_coords[-1][0], c_end[1] - raw_coords[-1][1]) > 1e-3:
        for i in range(len(raw_coords) - 1, -1, -1):
            pt = raw_coords[i]
            if math.hypot(pt[0] - c_end[0], pt[1] - c_end[1]) <= 1e-3:
                drop_suffix = total - cum[i]
                break
        else:
            drop_suffix = max(0.0, total - float(raw_ls.project(Point(c_end))))

    return drop_prefix, drop_suffix


def prunePathEndDefects(
    G,
    paths,
    rawLinestrings,
    cleanedLinestrings=None,
    maxCutSnapDist=60.0,
    *,
    lineage: EdgeLineage | None = None,
):
    """Trim matched paths corresponding to end-defects removed by :func:`pruneShapeEndDefects`.

    When topology and matched paths are loaded from a cache built on untrimmed shapes,
    this trims the defective prefix/suffix edges from each affected path and removes
    any topology edges that become unused as a result.
    """
    if cleanedLinestrings is None:
        cleanedLinestrings = pruneShapeEndDefects(rawLinestrings)

    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}
    dropped_undir: set[tuple[int, int, int]] = set()

    for sid, path in cleaned_paths.items():
        if not path or sid not in rawLinestrings or sid not in cleanedLinestrings:
            continue
        raw_ls = rawLinestrings[sid]
        clean_ls = cleanedLinestrings[sid]
        drop_prefix, drop_suffix = _dropped_end_lengths(raw_ls, clean_ls)

        if drop_suffix > 1e-3 and path:
            cut_x, cut_y = clean_ls.coords[-1]
            end_node = path[-1][1]
            end_dist = math.hypot(G.nodes[end_node]["x"] - cut_x, G.nodes[end_node]["y"] - cut_y)
            if end_dist > maxCutSnapDist:
                dropped_len = 0.0
                best_k = None
                best_score = None
                for k in range(len(path) - 1, 0, -1):
                    u, v, ek = path[k]
                    dropped_len += G[u][v][ek]["geom"].length
                    node = path[k - 1][1]
                    d_pt = math.hypot(G.nodes[node]["x"] - cut_x, G.nodes[node]["y"] - cut_y)
                    if d_pt <= maxCutSnapDist:
                        score = (abs(dropped_len - drop_suffix), d_pt)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_k = k
                if best_k is not None:
                    for u, v, ek in path[best_k:]:
                        dropped_undir.add((min(u, v), max(u, v), ek))
                    path = path[:best_k]

        if drop_prefix > 1e-3 and path:
            cut_x, cut_y = clean_ls.coords[0]
            start_node = path[0][0]
            start_dist = math.hypot(
                G.nodes[start_node]["x"] - cut_x, G.nodes[start_node]["y"] - cut_y
            )
            if start_dist > maxCutSnapDist:
                dropped_len = 0.0
                best_k = None
                best_score = None
                for k in range(1, len(path)):
                    u, v, ek = path[k - 1]
                    dropped_len += G[u][v][ek]["geom"].length
                    node = path[k][0]
                    d_pt = math.hypot(G.nodes[node]["x"] - cut_x, G.nodes[node]["y"] - cut_y)
                    if d_pt <= maxCutSnapDist:
                        score = (abs(dropped_len - drop_prefix), d_pt)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_k = k
                if best_k is not None:
                    for u, v, ek in path[:best_k]:
                        dropped_undir.add((min(u, v), max(u, v), ek))
                    path = path[best_k:]

        cleaned_paths[sid] = path

    if dropped_undir:
        used_undir = {
            (min(u, v), max(u, v), ek)
            for p in cleaned_paths.values()
            for u, v, ek in p
        }
        removed_edges = dropped_undir - used_undir
        for u, v, ek in removed_edges:
            if G.has_edge(u, v, key=ek):
                G.remove_edge(u, v, key=ek)
            if G.has_edge(v, u, key=ek):
                G.remove_edge(v, u, key=ek)
        if lineage is not None and removed_edges:
            lineage.compose_step({canonical_edge(u, v, ek): () for u, v, ek in removed_edges})
        G.remove_nodes_from(list(nx.isolates(G)))

    return G, cleaned_paths


def pruneSpuriousReversals(paths, G, routeLines, maxDistToTurnaround=40.0, minTurnaroundLength=80.0):
    """Strip spurious ``u -> v -> u`` backtracking bounces from matched paths.

    Preserves legitimate out-and-back segments when the raw GTFS shape passes
    within *maxDistToTurnaround* metres of node ``v`` and the segment is at least
    *minTurnaroundLength* metres long.
    """
    cleaned = {}
    for shape_id, path in paths.items():
        seq = list(path)
        ls = routeLines.get(shape_id)
        changed = True
        while changed and len(seq) >= 2:
            changed = False
            for i in range(len(seq) - 1):
                u1, v1, _ = seq[i]
                u2, v2, _ = seq[i + 1]
                if u1 == v2 and v1 == u2:
                    elen = G[u1][v1][seq[i][2]]["geom"].length
                    vx, vy = G.nodes[v1]["x"], G.nodes[v1]["y"]
                    d_to_v = ls.distance(Point(vx, vy)) if ls is not None else float("inf")
                    if d_to_v >= maxDistToTurnaround or elen < minTurnaroundLength:
                        del seq[i : i + 2]
                        changed = True
                        break
        cleaned[shape_id] = seq
    return cleaned


def _record_run_lineage(
    step_map: dict[CanonicalEdge, list[tuple[CanonicalEdge, int]]],
    old_edges: Sequence[tuple[int, int, int]],
    repl_edges: Sequence[tuple[int, int, int]],
) -> None:
    """Append replacement lineage entries for every directed edge in *old_edges*."""
    for u, v, k in old_edges:
        old_c = canonical_edge(u, v, k)
        old_dir = directed_orientation(u, v)
        bucket = step_map.setdefault(old_c, [])
        for ra, rb, rk in repl_edges:
            bucket.append((canonical_edge(ra, rb, rk), old_dir * directed_orientation(ra, rb)))


def unpinchParallelCorridorBridges(
    G,
    paths,
    maxBridgeLength=30.0,
    minParallelDot=0.85,
    *,
    lineage: EdgeLineage | None = None,
):
    """Unpinch short spurious bridge edges fusing two parallel divided-highway carriageways.

    When two degree-3 nodes ``u`` and ``v`` are joined by a short bridge edge and every
    matched path traversing ``u`` or ``v`` splits cleanly into two non-crossing, nearly
    parallel through-pairs ``(a1, b1)`` and ``(a2, b2)`` (with no cross-traffic or
    turns between ``a1/a2`` or ``b1/b2``), remove the pinch bridge and connect ``a1<->b1``
    and ``a2<->b2`` directly.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    candidates = []
    seen = set()
    for u, v, k, ed in G.edges(keys=True, data=True):
        if u >= v or (u, v) in seen:
            continue
        seen.add((u, v))
        if ed["geom"].length > maxBridgeLength:
            continue
        if G.out_degree(u) != 3 or G.out_degree(v) != 3:
            continue
        if len(G[u]) != 3 or len(G[v]) != 3:
            continue
        candidates.append((u, v))

    for u, v in candidates:
        if u not in G or v not in G:
            continue
        if G.out_degree(u) != 3 or G.out_degree(v) != 3 or not G.has_edge(u, v):
            continue
        u_other = [n for n in G[u] if n != v]
        v_other = [n for n in G[v] if n != u]
        if len(u_other) != 2 or len(v_other) != 2 or set(u_other) & set(v_other):
            continue

        pairs = set()
        valid = True
        for path in cleaned_paths.values():
            if not path:
                continue
            if path[0][0] in (u, v) or path[-1][1] in (u, v):
                valid = False
                break
            for idx, (a, b, _) in enumerate(path):
                if (a, b) == (u, v):
                    if idx == 0 or idx == len(path) - 1:
                        valid = False
                        break
                    prev_u, next_v = path[idx - 1][0], path[idx + 1][1]
                    if prev_u not in u_other or next_v not in v_other:
                        valid = False
                        break
                    pairs.add((prev_u, next_v))
                elif (a, b) == (v, u):
                    if idx == 0 or idx == len(path) - 1:
                        valid = False
                        break
                    prev_v, next_u = path[idx - 1][0], path[idx + 1][1]
                    if next_u not in u_other or prev_v not in v_other:
                        valid = False
                        break
                    pairs.add((next_u, prev_v))
                elif b == u and (idx + 1 >= len(path) or path[idx + 1][1] != v):
                    valid = False
                    break
                elif b == v and (idx + 1 >= len(path) or path[idx + 1][1] != u):
                    valid = False
                    break
            if not valid:
                break

        if not valid or len(pairs) != 2:
            continue
        (a1, b1), (a2, b2) = sorted(pairs)
        if a1 == a2 or b1 == b2:
            continue
        if G.has_edge(a1, b1) or G.has_edge(a2, b2):
            continue

        p_a1 = np.array([G.nodes[a1]["x"], G.nodes[a1]["y"]], dtype=float)
        p_b1 = np.array([G.nodes[b1]["x"], G.nodes[b1]["y"]], dtype=float)
        p_a2 = np.array([G.nodes[a2]["x"], G.nodes[a2]["y"]], dtype=float)
        p_b2 = np.array([G.nodes[b2]["x"], G.nodes[b2]["y"]], dtype=float)
        v1 = p_b1 - p_a1
        v2 = p_b2 - p_a2
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-3 or n2 < 1e-3:
            continue
        if abs(float(np.dot(v1 / n1, v2 / n2))) < minParallelDot:
            continue

        ls1 = LineString([tuple(p_a1), tuple(p_b1)])
        ls2 = LineString([tuple(p_a2), tuple(p_b2)])
        if ls1.intersects(ls2):
            continue

        for src, dst, ls in ((a1, b1, ls1), (a2, b2, ls2)):
            G.add_edge(src, dst, key=0, geom=ls, length=ls.length, terminal=False)
            ls_rev = LineString(list(reversed(ls.coords)))
            G.add_edge(dst, src, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

        if lineage is not None:
            step: dict[CanonicalEdge, list[tuple[CanonicalEdge, int]]] = {}
            for a_end, b_end in ((a1, b1), (a2, b2)):
                new_c = canonical_edge(a_end, b_end, 0)
                new_dir = directed_orientation(a_end, b_end)
                for old_a, old_b in ((a_end, u), (v, b_end)):
                    keys = set(G[old_a].get(old_b, ())) | set(G[old_b].get(old_a, ()))
                    for ok in keys:
                        step.setdefault(canonical_edge(old_a, old_b, ok), []).append(
                            (new_c, directed_orientation(old_a, old_b) * new_dir)
                        )
            uv_keys = set(G[u].get(v, ())) | set(G[v].get(u, ()))
            uv_dir = directed_orientation(u, v)
            for ok in uv_keys:
                step[canonical_edge(u, v, ok)] = [
                    (canonical_edge(a1, b1, 0), uv_dir * directed_orientation(a1, b1)),
                    (canonical_edge(a2, b2, 0), uv_dir * directed_orientation(a2, b2)),
                ]
            lineage.compose_step(step)

        replace_fwd = {(a1, u, v, b1): (a1, b1, 0), (a2, u, v, b2): (a2, b2, 0)}
        replace_rev = {(b1, v, u, a1): (b1, a1, 0), (b2, v, u, a2): (b2, a2, 0)}
        for sid, path in cleaned_paths.items():
            new_path = []
            i = 0
            n = len(path)
            while i < n:
                if i + 2 < n:
                    quad = (path[i][0], path[i][1], path[i + 1][1], path[i + 2][1])
                    if path[i + 1][0] == path[i][1] and path[i + 2][0] == path[i + 1][1]:
                        if quad in replace_fwd:
                            new_path.append(replace_fwd[quad])
                            i += 3
                            continue
                        if quad in replace_rev:
                            new_path.append(replace_rev[quad])
                            i += 3
                            continue
                new_path.append(path[i])
                i += 1
            cleaned_paths[sid] = new_path

        G.remove_nodes_from([u, v])

    return G, cleaned_paths


def collapseParallelTransitBypasses(
    G,
    paths,
    schedule=None,
    minLength=50.0,
    maxLength=300.0,
    maxMidDist=45.0,
    minMultiRatio=0.5,
    *,
    altLenSlack=60.0,
    straightenMinChord=20.0,
    straightenMaxPerp=15.0,
    lineage: EdgeLineage | None = None,
):
    """Merge short single-route parallel bypasses onto their adjacent multi-route street.

    When a transit-only right-of-way (e.g. the ION track beside Courtland Ave at
    Block Line Station) separates by <= *maxMidDist* metres from a parallel
    multi-route street corridor for <= *maxLength* metres and rejoins at both ends,
    reroute the bypass shapes onto the parallel corridor and drop the bypass edge.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    shape_to_route = {
        sid: next(iter(rset)) for sid, rset in _build_shape_to_routes(schedule).items() if rset
    }
    U = _build_undirected_road_graph(G, with_geometry=True)

    for sid, p in cleaned_paths.items():
        r = shape_to_route.get(sid, sid)
        for u, v, _ in p:
            a, b = (u, v) if u < v else (v, u)
            if U.has_edge(a, b):
                U[a][b]["routes"].add(r)

    candidates = [
        (u, v, d)
        for u, v, d in U.edges(data=True)
        if len(d["routes"]) == 1 and minLength <= d["length"] <= maxLength
    ]

    for u, v, d in candidates:
        if not U.has_edge(u, v) or not G.has_edge(u, v):
            continue
        r_only = next(iter(d["routes"]))
        U_tmp = U.copy()
        U_tmp.remove_edge(u, v)
        try:
            alt = nx.shortest_path(U_tmp, u, v, weight="length")
            alt_len = nx.shortest_path_length(U_tmp, u, v, weight="length")
        except nx.NetworkXNoPath:
            continue
        if alt_len > d["length"] * 1.6 + altLenSlack:
            continue

        alt_coords = []
        multi_len = 0.0
        alt_edges_fwd = []
        valid_alt = True
        for a, b in zip(alt[:-1], alt[1:]):
            if not G.has_edge(a, b):
                valid_alt = False
                break
            k_ab = next(iter(G[a][b]))
            alt_edges_fwd.append((a, b, k_ab))
            ed = U[a][b]
            if len(ed["routes"] - {r_only}) >= 2:
                multi_len += ed["length"]
            pts = list(ed["geom"].coords)
            if alt_coords and (
                math.hypot(pts[0][0] - alt_coords[-1][0], pts[0][1] - alt_coords[-1][1])
                > math.hypot(pts[-1][0] - alt_coords[-1][0], pts[-1][1] - alt_coords[-1][1])
            ):
                pts.reverse()
            alt_coords.extend(pts)

        if not valid_alt or multi_len < minMultiRatio * d["length"] or len(alt_coords) < 2:
            continue

        alt_ls = LineString(alt_coords)
        mid = d["geom"].interpolate(0.5, normalized=True)
        if alt_ls.distance(mid) > maxMidDist:
            continue

        alt_edges_rev = []
        for a, b in zip(reversed(alt[1:]), reversed(alt[:-1])):
            if not G.has_edge(a, b):
                valid_alt = False
                break
            alt_edges_rev.append((a, b, next(iter(G[a][b]))))
        if not valid_alt:
            continue

        used_repl: list[tuple[CanonicalEdge, int]] = []
        used_repl_seen: set[CanonicalEdge] = set()
        saw_bypass_path = False
        uv_dir = directed_orientation(u, v)
        for sid, p in cleaned_paths.items():
            if not any((a, b) in ((u, v), (v, u)) for a, b, _ in p):
                continue
            saw_bypass_path = True
            new_p = []
            from_repl: list[bool] = []
            for a, b, k in p:
                if (a, b) == (u, v):
                    new_p.extend(alt_edges_fwd)
                    from_repl.extend([True] * len(alt_edges_fwd))
                elif (a, b) == (v, u):
                    new_p.extend(alt_edges_rev)
                    from_repl.extend([True] * len(alt_edges_rev))
                else:
                    new_p.append((a, b, k))
                    from_repl.append(False)
            # Cancel backtracks while remembering which surviving edges came from alt.
            stack: list[tuple[int, int, int]] = []
            stack_repl: list[bool] = []
            for edge, is_repl in zip(new_p, from_repl):
                if stack and stack[-1][0] == edge[1] and stack[-1][1] == edge[0]:
                    stack.pop()
                    stack_repl.pop()
                else:
                    stack.append(edge)
                    stack_repl.append(is_repl)
            cleaned_paths[sid] = stack
            if lineage is not None:
                for (ra, rb, rk), is_repl in zip(stack, stack_repl):
                    if not is_repl:
                        continue
                    rc = canonical_edge(ra, rb, rk)
                    if rc not in used_repl_seen:
                        used_repl_seen.add(rc)
                        used_repl.append((rc, uv_dir * directed_orientation(ra, rb)))

        if lineage is not None:
            uv_keys = set(G[u].get(v, ())) | set(G[v].get(u, ()))
            if not used_repl and not saw_bypass_path:
                used_repl = [
                    (canonical_edge(ra, rb, rk), uv_dir * directed_orientation(ra, rb))
                    for ra, rb, rk in alt_edges_fwd
                ]
            lineage.compose_step({canonical_edge(u, v, ok): used_repl for ok in uv_keys})

        for a, b in ((u, v), (v, u)):
            if G.has_edge(a, b):
                G.remove_edges_from([(a, b, k) for k in list(G[a][b])])
        U.remove_edge(u, v)

        # Straighten any Voronoi zigzag along the degree-2 interior of *alt* so the
        # merged corridor runs smoothly without stair-step kinks.
        i_start = 0
        while i_start < len(alt) - 2:
            if alt[i_start] not in G:
                i_start += 1
                continue
            j_end = i_start + 1
            while j_end < len(alt) - 1 and alt[j_end] in G and len(G[alt[j_end]]) == 2:
                j_end += 1
            if j_end - i_start >= 2 and alt[j_end] in G:
                chain = alt[i_start : j_end + 1]
                p_a = np.array([G.nodes[chain[0]]["x"], G.nodes[chain[0]]["y"]], dtype=float)
                p_b = np.array([G.nodes[chain[-1]]["x"], G.nodes[chain[-1]]["y"]], dtype=float)
                chord = p_b - p_a
                chord_len = float(np.linalg.norm(chord))
                if chord_len > straightenMinChord:
                    u_c = chord / chord_len
                    projs = []
                    ok = True
                    for mid_n in chain[1:-1]:
                        pm = np.array([G.nodes[mid_n]["x"], G.nodes[mid_n]["y"]], dtype=float)
                        rel = pm - p_a
                        t_m = float(np.dot(rel, u_c))
                        perp = float(np.linalg.norm(rel - t_m * u_c))
                        if perp > straightenMaxPerp or t_m <= 1.0 or t_m >= chord_len - 1.0:
                            ok = False
                            break
                        projs.append((mid_n, t_m))
                    if ok and all(projs[k][1] < projs[k + 1][1] for k in range(len(projs) - 1)):
                        for mid_n, t_m in projs:
                            p_new = p_a + t_m * u_c
                            G.nodes[mid_n]["x"] = float(p_new[0])
                            G.nodes[mid_n]["y"] = float(p_new[1])
                        for a_c, b_c in zip(chain[:-1], chain[1:]):
                            pa = (G.nodes[a_c]["x"], G.nodes[a_c]["y"])
                            pb = (G.nodes[b_c]["x"], G.nodes[b_c]["y"])
                            ls_ab = LineString([pa, pb])
                            ls_ba = LineString([pb, pa])
                            if G.has_edge(a_c, b_c):
                                for k_c in G[a_c][b_c]:
                                    G[a_c][b_c][k_c]["geom"] = ls_ab
                                    G[a_c][b_c][k_c]["length"] = ls_ab.length
                            if G.has_edge(b_c, a_c):
                                for k_c in G[b_c][a_c]:
                                    G[b_c][a_c][k_c]["geom"] = ls_ba
                                    G[b_c][a_c][k_c]["length"] = ls_ba.length
            i_start = j_end

    G.remove_nodes_from(list(nx.isolates(G)))
    return G, cleaned_paths


def _index_path_nodes(paths):
    """Build *(pinned, used_nodes, node_to_sids)* index structures for pass-through merging."""
    pinned = set()
    used_nodes = set()
    node_to_sids = {}
    for sid, p in paths.items():
        if not p:
            continue
        pinned.add(p[0][0])
        pinned.add(p[-1][1])
        for u, v, _ in p:
            used_nodes.add(u)
            used_nodes.add(v)
            node_to_sids.setdefault(u, set()).add(sid)
            node_to_sids.setdefault(v, set()).add(sid)
        for (u1, v1, _), (u2, v2, _) in zip(p[:-1], p[1:]):
            if v1 != u2 or u1 == v2:
                pinned.add(v1)
    return pinned, used_nodes, node_to_sids


def _deg2_neighbors(G, w):
    """Return *(n1, n2)* if *w* is a simple bidirectional degree-2 node, else *None*."""
    nbrs = set(G.successors(w)) | set(G.predecessors(w))
    if len(nbrs) != 2 or w in nbrs:
        return None
    n1, n2 = tuple(nbrs)
    if (
        len(G[n1].get(w, {})) != 1
        or len(G[w].get(n2, {})) != 1
        or len(G[n2].get(w, {})) != 1
        or len(G[w].get(n1, {})) != 1
    ):
        return None
    return n1, n2


def _replace_chain_in_paths(cleaned_paths, node_to_sids, chain):
    """Replace forward and reverse traversals of *chain* with a direct edge in *cleaned_paths*."""
    n0, nm = chain[0], chain[-1]
    m = len(chain) - 1
    fwd_pairs = list(zip(chain[:-1], chain[1:]))
    rev_pairs = list(zip(reversed(chain[1:]), reversed(chain[:-1])))
    affected = list(node_to_sids.get(chain[1], ()))
    for sid in affected:
        p = cleaned_paths[sid]
        new_p = []
        idx = 0
        plen = len(p)
        while idx < plen:
            if idx + m <= plen:
                sub = [(e[0], e[1]) for e in p[idx : idx + m]]
                if sub == fwd_pairs:
                    new_p.append((n0, nm, 0))
                    idx += m
                    continue
                if sub == rev_pairs:
                    new_p.append((nm, n0, 0))
                    idx += m
                    continue
            new_p.append(p[idx])
            idx += 1
        cleaned_paths[sid] = new_p


def _merge_stairstep_chains(
    G,
    cleaned_paths,
    pinned,
    used_nodes,
    node_to_sids,
    *,
    max_total_len=450.0,
    max_seg_len=150.0,
    max_perp_dev=40.0,
    max_dev_ratio=0.18,
    max_length_ratio=1.25,
    cos_span=math.cos(math.radians(45.0)),
    lineage: EdgeLineage | None = None,
):
    """Merge short Voronoi stair-step degree-2 chains with small chord deviation."""
    free = {
        w
        for w in G.nodes()
        if w not in pinned and w in used_nodes and _deg2_neighbors(G, w) is not None
    }
    if not free:
        return False

    visited_chains = set()
    candidates = []
    for u in list(G.nodes()):
        if u in free:
            continue
        for v in set(G.successors(u)):
            if v not in free:
                continue
            full_chain = [u, v]
            prev, cur = u, v
            while cur in free:
                nbrs = [n for n in _deg2_neighbors(G, cur) if n != prev]
                if len(nbrs) != 1 or nbrs[0] in full_chain:
                    break
                nxt = nbrs[0]
                full_chain.append(nxt)
                prev, cur = cur, nxt
            if len(full_chain) < 4 or full_chain[-1] in free:
                continue
            key = (
                tuple(full_chain)
                if full_chain[0] <= full_chain[-1]
                else tuple(reversed(full_chain))
            )
            if key in visited_chains:
                continue
            visited_chains.add(key)

            # Split at long segments (> max_seg_len) so short stair-step subchains are isolated
            # without collapsing genuine long curves or street corners.
            run_start = 0
            for idx in range(len(full_chain) - 1):
                a, b = full_chain[idx], full_chain[idx + 1]
                seg_len = G[a][b][next(iter(G[a][b]))]["geom"].length
                if seg_len > max_seg_len:
                    if idx - run_start >= 3:
                        candidates.append(full_chain[run_start : idx + 1])
                    run_start = idx + 1
            if (len(full_chain) - 1) - run_start >= 3:
                candidates.append(full_chain[run_start:])

    merged_any = False
    for chain in candidates:
        n0, nm = chain[0], chain[-1]
        if n0 == nm or n0 not in G or nm not in G:
            continue
        if any(mid not in G for mid in chain[1:-1]):
            continue
        if G.has_edge(n0, nm) or G.has_edge(nm, n0):
            continue

        total_len = 0.0
        coords = []
        geoms = []
        chain_edges = []
        valid = True
        for a, b in zip(chain[:-1], chain[1:]):
            if not G.has_edge(a, b) or not G.has_edge(b, a) or len(G[a][b]) != 1 or len(G[b][a]) != 1:
                valid = False
                break
            k_ab = next(iter(G[a][b]))
            chain_edges.append((a, b, k_ab))
            g = G[a][b][k_ab]["geom"]
            geoms.append(g)
            total_len += g.length
            coords.extend(list(g.coords) if not coords else list(g.coords)[1:])
        if not valid or total_len > max_total_len:
            continue

        p0 = np.array(coords[0], dtype=float)
        p1 = np.array(coords[-1], dtype=float)
        chord = p1 - p0
        chord_len = float(np.linalg.norm(chord))
        if chord_len <= 1e-6 or total_len > max_length_ratio * chord_len:
            continue

        u_chord = chord / chord_len
        max_perp = max(
            float(
                np.linalg.norm(
                    (np.array(pt, dtype=float) - p0)
                    - float(np.dot(np.array(pt, dtype=float) - p0, u_chord)) * u_chord
                )
            )
            for pt in coords[1:-1]
        )
        if max_perp > max_perp_dev or (max_perp / chord_len) > max_dev_ratio:
            continue

        _, d_start = getDirection(geoms[0], True)
        _, d_end = getDirection(geoms[-1], False)
        if float(np.dot(d_start, -d_end)) < cos_span:
            continue

        # Require an actual alternating zig-zag / stair-step (consecutive turns of
        # opposite sign), so single-direction curves and street corners stay intact.
        turn_crosses = []
        for g1, g2 in zip(geoms[:-1], geoms[1:]):
            _, v_in = getDirection(g1, False)
            _, v_out = getDirection(g2, True)
            v_in = -v_in
            turn_crosses.append(float(v_in[0] * v_out[1] - v_in[1] * v_out[0]))
        if not any(c1 * c2 < -1e-6 for c1, c2 in zip(turn_crosses[:-1], turn_crosses[1:])):
            continue

        ls_fwd = LineString(coords)
        ls_rev = LineString(list(reversed(coords)))
        G.add_edge(n0, nm, key=0, geom=ls_fwd, length=ls_fwd.length, terminal=False)
        G.add_edge(nm, n0, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)
        if lineage is not None:
            new_c = canonical_edge(n0, nm, 0)
            new_dir = directed_orientation(n0, nm)
            lineage.compose_step(
                {
                    canonical_edge(a, b, k_ab): [(new_c, directed_orientation(a, b) * new_dir)]
                    for a, b, k_ab in chain_edges
                }
            )
        _replace_chain_in_paths(cleaned_paths, node_to_sids, chain)
        for mid in chain[1:-1]:
            G.remove_node(mid)
            used_nodes.discard(mid)
            node_to_sids.pop(mid, None)
        merged_any = True

    return merged_any


def mergeColinearPassthroughs(
    G,
    paths,
    maxTurnDeg=30.0,
    maxSpanDeg=45.0,
    mergeMicroStubs=True,
    *,
    microMinLen=15.0,
    microMaxLen=40.0,
    microLatJog=6.0,
    stairstepMaxTotalLen=450.0,
    stairstepMaxSegLen=150.0,
    stairstepMaxPerpDev=40.0,
    lineage: EdgeLineage | None = None,
):
    """Strip unused terminal stubs and merge gentle degree-2 pass-through nodes.

    Nodes where any matched path starts, ends, branches, or reverses are kept
    intact, as are street corners exceeding *maxTurnDeg* locally or *maxSpanDeg*
    end-to-end across the merged edge, while short Voronoi stair-step chains
    with small lateral chord deviation are collapsed into a single edge.
    """
    G = G.copy()
    term_edges = [
        (u, v, k)
        for u, v, k, d in G.edges(keys=True, data=True)
        if d.get("terminal")
    ]
    if lineage is not None and term_edges:
        lineage.compose_step({canonical_edge(u, v, k): () for u, v, k in term_edges})
    G.remove_edges_from(term_edges)
    G.remove_nodes_from(list(nx.isolates(G)))

    cleaned_paths = {sid: list(p) for sid, p in paths.items()}
    cos_turn = math.cos(math.radians(maxTurnDeg))
    cos_span = math.cos(math.radians(maxSpanDeg))
    pinned, used_nodes, node_to_sids = _index_path_nodes(cleaned_paths)

    def _merge_colinear_pass():
        changed = True
        while changed:
            changed = False
            for w in list(G.nodes()):
                if w not in G or w in pinned or w not in used_nodes:
                    continue
                nbrs = _deg2_neighbors(G, w)
                if nbrs is None:
                    continue
                n1, n2 = nbrs
                if G.has_edge(n1, n2) or G.has_edge(n2, n1):
                    continue

                k1 = next(iter(G[n1][w]))
                k2 = next(iter(G[w][n2]))
                g1 = G[n1][w][k1]["geom"]
                g2 = G[w][n2][k2]["geom"]
                _, d1_in = getDirection(g1, False)
                _, d2_in = getDirection(g2, True)
                dot_turn = float(np.dot(-d1_in, d2_in))
                if dot_turn < cos_turn:
                    if not mergeMicroStubs:
                        continue
                    min_len = min(g1.length, g2.length)
                    max_len = max(g1.length, g2.length)
                    lat_jog = min_len * math.sqrt(max(0.0, 1.0 - dot_turn * dot_turn))
                    if not (
                        min_len < microMinLen
                        and max_len >= microMaxLen
                        and dot_turn >= cos_span
                        and lat_jog < microLatJog
                    ):
                        continue
                _, d1_start = getDirection(g1, True)
                _, d2_end = getDirection(g2, False)
                if float(np.dot(d1_start, -d2_end)) < cos_span:
                    continue

                coords_12 = list(g1.coords) + list(g2.coords)[1:]
                ls_12 = LineString(coords_12)
                ls_21 = LineString(list(reversed(coords_12)))
                G.add_edge(n1, n2, key=0, geom=ls_12, length=ls_12.length, terminal=False)
                G.add_edge(n2, n1, key=0, geom=ls_21, length=ls_21.length, terminal=False)
                if lineage is not None:
                    new_c = canonical_edge(n1, n2, 0)
                    new_dir = directed_orientation(n1, n2)
                    lineage.compose_step(
                        {
                            canonical_edge(n1, w, k1): [
                                (new_c, directed_orientation(n1, w) * new_dir)
                            ],
                            canonical_edge(w, n2, k2): [
                                (new_c, directed_orientation(w, n2) * new_dir)
                            ],
                        }
                    )
                _replace_chain_in_paths(cleaned_paths, node_to_sids, [n1, w, n2])
                G.remove_node(w)
                used_nodes.discard(w)
                node_to_sids.pop(w, None)
                changed = True

    _merge_colinear_pass()
    if _merge_stairstep_chains(
        G,
        cleaned_paths,
        pinned,
        used_nodes,
        node_to_sids,
        max_total_len=stairstepMaxTotalLen,
        max_seg_len=stairstepMaxSegLen,
        max_perp_dev=stairstepMaxPerpDev,
        cos_span=cos_span,
        lineage=lineage,
    ):
        _merge_colinear_pass()

    return G, cleaned_paths


# Minimum undirected degree of an external neighbor for it to count as a street
# junction when absorbing a short single-edge driveway neck of a 1-portal loop.
_SINGLE_PORTAL_MIN_JUNCTION_DEGREE = 3
# Degenerate vector norm guard for axis normalization.
_AXIS_NORM_EPS = 1e-6
# Ground-metre perimeter cap for terminal loops collapsed as physical infrastructure.
_TERMINAL_LOOP_MAX_PERIMETER_M = 400.0
# Terminal loops up to this perimeter (px at Reference Zoom) are too small to read as
# separate streets: the station pill covers most of the loop, leaving only stray forks.
_CLUTTER_LOOP_MAX_PERIMETER_PX = 60.0
# Ground cap (m) on the above, so coarse Zoom Bands never absorb whole city blocks.
_CLUTTER_LOOP_MAX_PERIMETER_M = 900.0
# Fewest terminating routes for a clutter-sized terminal loop to collapse.
_CLUTTER_LOOP_MIN_ROUTES = 2
# Longest loop perimeter (ground metres) collapsed when a terminal has one way in and
# out, tuned on Hwy 407 Bus Terminal, whose two loops are 610 m and 640 m around.
_SINGLE_ENTRANCE_LOOP_MAX_PERIMETER_M = 800.0
# Length limits (ground metres) at or below this belong to street-level bands, where even a
# short terminal driveway is worth drawing (the limit there is about 80 m).
_STREET_LEVEL_SPUR_MAX_LENGTH_M = 120.0
# Fewest edges in a trip that uses a terminal driveway and goes on to another street.
_MIN_SPUR_TRIP_EDGES = 2
# Fewer routes than this, counting those that pass through, still draw cleanly around a loop that size (e.g. the five at
# Sunrise Centre).
_SINGLE_ENTRANCE_LOOP_MIN_ROUTES = 6


def collapseTerminalStations(
    G,
    paths,
    schedule=None,
    minRoutes=3,
    clusterDist=180.0,
    localRadius=110.0,
    maxCyclePerimeter=_TERMINAL_LOOP_MAX_PERIMETER_M,
    spurRadius=60.0,
    minOffsetForT=25.0,
    minStemLength=160.0,
    *,
    maxPortals=2,
    minServingRoutes=0,
    lineage: EdgeLineage | None = None,
):
    """Collapse 1- or 2-portal multi-route terminal loops into an anchor or hub.

    Bus terminals built around a building loop (with one or two boundary
    portals) often have routes looping around and terminating at separate
    bus-bay nodes, producing tangled overlapping paths. This detects compact
    cyclic zones with at least *minRoutes* distinct terminating routes and
    either one or two boundary portals.

    - For a single-portal balloon loop (1 portal), if the portal connects via
      a single short driveway neck (length <= *spurRadius*) to an uncollapsed
      street junction (degree >= 3), the neck is absorbed into the zone so the
      junction becomes the anchor. The loop collapses directly onto the anchor
      node with no synthetic stub, so terminating routes end on the approach
      corridor at the anchor and through-running loop routes pass cleanly
      through it.
    - For a two-sided terminal loop (2 portals) whose bays sit inline with the
      two portals (perpendicular offset < *minOffsetForT*), the interior loop
      is replaced by a single central hub node ``H`` connected to both portals
      (``p0 -- H -- p1``).
    - For a two-sided terminal loop whose bays are offset off the street spine
      (perpendicular offset >= *minOffsetForT*), the interior loop is replaced
      by a T-junction node ``J`` on ``p0 -- p1`` with a perpendicular station
      stub ``J -- H`` of length at least *minStemLength*, and all routes
      serving the zone are routed into ``H``. Pass ``minOffsetForT=None`` to
      always use the inline hub instead.

    Zones with more than *maxPortals* portals, or used by fewer than
    *minServingRoutes* routes (terminating or passing through), are left alone.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    shape_to_routes = _build_shape_to_routes(schedule)
    U = _build_undirected_road_graph(G)

    term_routes_at_node: dict[int, set[str]] = {}
    for sid, p in cleaned_paths.items():
        if not p:
            continue
        routes = shape_to_routes.get(sid, {sid})
        for node in (p[0][0], p[-1][1]):
            if node in U:
                term_routes_at_node.setdefault(node, set()).update(routes)

    term_nodes = list(term_routes_at_node)
    cluster_g = nx.Graph()
    cluster_g.add_nodes_from(term_nodes)
    for n in term_nodes:
        dists = nx.single_source_dijkstra_path_length(
            U, n, cutoff=clusterDist, weight="length"
        )
        for m in dists:
            if m in term_routes_at_node and m > n:
                cluster_g.add_edge(n, m)

    next_id = max((n for n in G.nodes if isinstance(n, int)), default=0) + 1
    collapsed_nodes: set[int] = set()

    for comp in nx.connected_components(cluster_g):
        comp_routes = set()
        for n in comp:
            comp_routes |= term_routes_at_node[n]
        if len(comp_routes) < minRoutes:
            continue

        near: set[int] = set()
        for n in comp:
            if n in U:
                dists = nx.single_source_dijkstra_path_length(
                    U, n, cutoff=localRadius, weight="length"
                )
                near.update(dists)
        sub = U.subgraph(near)
        cycles = [
            cyc
            for cyc in nx.minimum_cycle_basis(sub)
            if sum(U[a][b]["length"] for a, b in zip(cyc, cyc[1:] + [cyc[0]]))
            <= maxCyclePerimeter
            and (set(cyc) & comp)
        ]
        if not cycles:
            continue

        zone: set[int] = set()
        for cyc in cycles:
            zone.update(cyc)
        for n in comp:
            if n in zone or n not in sub:
                continue
            best_path = None
            for z in zone:
                if z not in sub:
                    continue
                try:
                    sp = nx.shortest_path(sub, n, z, weight="length")
                    sp_len = sum(U[a][b]["length"] for a, b in zip(sp[:-1], sp[1:]))
                    if sp_len <= spurRadius and (
                        best_path is None or sp_len < best_path[0]
                    ):
                        best_path = (sp_len, sp)
                except nx.NetworkXNoPath:
                    pass
            if best_path is not None:
                zone.update(best_path[1])

        for zcomp in list(nx.connected_components(U.subgraph(zone))):
            if zcomp & collapsed_nodes or not (zcomp <= set(G.nodes)):
                continue
            z_routes = set()
            for n in zcomp:
                z_routes |= term_routes_at_node.get(n, set())
            if len(z_routes) < minRoutes:
                continue

            portals = sorted(
                n for n in zcomp if any(nbr not in zcomp for nbr in U.neighbors(n))
            )
            # Only collapse single-portal balloon loops (1 portal) and two-sided
            # terminal loops (2 portals); multi-portal (>2) hubs create
            # high-degree star junctions with acute angles.
            if not 1 <= len(portals) <= min(maxPortals, 2):
                continue
            if minServingRoutes > 0:
                serving = set()
                for sid, path in cleaned_paths.items():
                    if any(u in zcomp and v in zcomp for u, v, _ in path):
                        serving |= shape_to_routes.get(sid, {sid})
                if len(serving) < minServingRoutes:
                    continue

            is_single_portal = len(portals) == 1
            if is_single_portal:
                p0 = portals[0]
                ext_nbrs = [nbr for nbr in U.neighbors(p0) if nbr not in zcomp]
                anchor = p0
                if len(ext_nbrs) == 1:
                    ext = ext_nbrs[0]
                    if (
                        ext not in collapsed_nodes
                        and U[p0][ext]["length"] <= spurRadius
                        and U.degree(ext) >= _SINGLE_PORTAL_MIN_JUNCTION_DEGREE
                    ):
                        zcomp = set(zcomp) | {ext}
                        anchor = ext
                        portals = [anchor]
                interior = zcomp - {anchor}
                if not interior:
                    continue
                use_t = False
            else:
                interior = zcomp - set(portals)
                if not interior:
                    continue

                p0, p1 = portals
                x0, y0 = G.nodes[p0]["x"], G.nodes[p0]["y"]
                x1, y1 = G.nodes[p1]["x"], G.nodes[p1]["y"]
                dx, dy = x1 - x0, y1 - y0
                spine_len = math.hypot(dx, dy)

                use_t = False
                if spine_len > _AXIS_NORM_EPS and minOffsetForT is not None:
                    ux, uy = dx / spine_len, dy / spine_len
                    nx_v, ny_v = -uy, ux
                    z_terms = [n for n in zcomp if n in term_routes_at_node]
                    cx = sum(G.nodes[n]["x"] for n in z_terms) / len(z_terms)
                    cy = sum(G.nodes[n]["y"] for n in z_terms) / len(z_terms)
                    along = (cx - x0) * ux + (cy - y0) * uy
                    perp = (cx - x0) * nx_v + (cy - y0) * ny_v
                    use_t = abs(perp) >= minOffsetForT

                hx = 0.5 * (x0 + x1)
                hy = 0.5 * (y0 + y1)

            collapsed_nodes.update(zcomp)
            internal_edges = [
                (u, v, k)
                for u, v, k in G.edges(keys=True)
                if u in zcomp and v in zcomp
            ]
            G.remove_edges_from(internal_edges)
            G.remove_nodes_from(interior)

            if is_single_portal:
                pass
            elif not use_t:
                hub = next_id
                next_id += 1
                junc = hub
                G.add_node(hub, x=hx, y=hy)

                for portal in portals:
                    px, py = G.nodes[portal]["x"], G.nodes[portal]["y"]
                    ls_ph = LineString([(px, py), (hx, hy)])
                    ls_hp = LineString([(hx, hy), (px, py)])
                    G.add_edge(
                        portal, hub, key=0, geom=ls_ph, length=ls_ph.length, terminal=False
                    )
                    G.add_edge(
                        hub, portal, key=0, geom=ls_hp, length=ls_hp.length, terminal=False
                    )
            else:
                t_clamped = max(0.25 * spine_len, min(0.75 * spine_len, along))
                jx = x0 + t_clamped * ux
                jy = y0 + t_clamped * uy
                stem_len = max(abs(perp), minStemLength)
                sign = 1.0 if perp >= 0 else -1.0
                hx = jx + sign * stem_len * nx_v
                hy = jy + sign * stem_len * ny_v

                junc = next_id
                hub = next_id + 1
                next_id += 2
                G.add_node(junc, x=jx, y=jy)
                G.add_node(hub, x=hx, y=hy)

                for portal in portals:
                    px, py = G.nodes[portal]["x"], G.nodes[portal]["y"]
                    ls_pj = LineString([(px, py), (jx, jy)])
                    ls_jp = LineString([(jx, jy), (px, py)])
                    G.add_edge(
                        portal, junc, key=0, geom=ls_pj, length=ls_pj.length, terminal=False
                    )
                    G.add_edge(
                        junc, portal, key=0, geom=ls_jp, length=ls_jp.length, terminal=False
                    )

                ls_jh = LineString([(jx, jy), (hx, hy)])
                ls_hj = LineString([(hx, hy), (jx, jy)])
                G.add_edge(
                    junc, hub, key=0, geom=ls_jh, length=ls_jh.length, terminal=False
                )
                G.add_edge(
                    hub, junc, key=0, geom=ls_hj, length=ls_hj.length, terminal=False
                )

            step_map: dict[CanonicalEdge, list[tuple[CanonicalEdge, int]]] = (
                {canonical_edge(u, v, k): [] for u, v, k in internal_edges}
                if lineage is not None
                else {}
            )
            for sid, path in cleaned_paths.items():
                if not path:
                    continue
                if not any(u in zcomp or v in zcomp for u, v, _ in path):
                    continue
                new_p = []
                idx = 0
                m = len(path)
                while idx < m:
                    u, v, k = path[idx]
                    if u in zcomp and v in zcomp:
                        run_start = u
                        j = idx
                        while j < m and path[j][0] in zcomp and path[j][1] in zcomp:
                            j += 1
                        run_end = path[j - 1][1]
                        starts_in = idx == 0
                        ends_in = j == m
                        if is_single_portal or (starts_in and ends_in):
                            repl = []
                        elif starts_in:
                            repl = (
                                [(hub, junc, 0), (junc, run_end, 0)]
                                if use_t
                                else [(hub, run_end, 0)]
                            )
                        elif ends_in:
                            repl = (
                                [(run_start, junc, 0), (junc, hub, 0)]
                                if use_t
                                else [(run_start, hub, 0)]
                            )
                        else:
                            repl = (
                                [
                                    (run_start, junc, 0),
                                    (junc, hub, 0),
                                    (hub, junc, 0),
                                    (junc, run_end, 0),
                                ]
                                if use_t
                                else [(run_start, hub, 0), (hub, run_end, 0)]
                            )
                        if lineage is not None:
                            _record_run_lineage(step_map, path[idx:j], repl)
                        new_p.extend(repl)
                        idx = j
                    else:
                        new_p.append((u, v, k))
                        idx += 1
                cleaned_paths[sid] = new_p
            if lineage is not None:
                lineage.compose_step(step_map)

    return G, cleaned_paths


# Mated-platform proportions, tuned on Fairway Station: the platform covers this share
# of the span between its extreme portals, but never less than the minimum half-length
# (metres), and shifts this fraction of the way from the bays toward the approaches.
_PLATFORM_SPAN_FRACTION = 0.8
_PLATFORM_MIN_HALF_LENGTH_M = 40.0
_PLATFORM_LATERAL_SHIFT_FRACTION = 0.25
# Portals this close to the platform midpoint (as a fraction of its half-length) can join
# either end of a rail-aligned platform.
_PLATFORM_MID_BAND_FRACTION = 0.25
# Distance (metres) back from the rail portal over which the rail corridor heading is measured.
_RAIL_HEADING_LOOKBACK_M = 200.0
# Distance (metres) back from a portal over which its street approach heading is measured;
# long enough to ignore the small kinks that map matching leaves at a portal.
_PORTAL_HEADING_LOOKBACK_M = 30.0
# Longest trip (metres) a route may make out of a terminal and back before the streets it
# uses count as separate from the terminal. The link between two driveways at Conestoga
# Station is about 85 m.
_TERMINAL_EXCURSION_MAX_LENGTH_M = 150.0


def _turn_angle(d_in, d_out) -> float:
    """Return the unsigned angle (radians) turned between two headings."""
    cross = d_in[0] * d_out[1] - d_in[1] * d_out[0]
    return abs(math.atan2(cross, float(np.dot(d_in, d_out))))


def _place_platform(portal_xy, center, axis, lateral, max_half_length):
    """Return ``(midpoint, half_length)`` of a platform along unit vector *axis*.

    The midpoint is centred between the extreme portals along *axis*, and moved off
    the bay centroid *center* by a fraction of the signed *lateral* distance.
    """
    normal = np.array([-axis[1], axis[0]])
    alongs = [float(np.dot(xy - center, axis)) for xy in portal_xy]
    half_span = (max(alongs) - min(alongs)) / 2
    half_length = min(
        max_half_length,
        max(_PLATFORM_MIN_HALF_LENGTH_M, _PLATFORM_SPAN_FRACTION * half_span),
    )
    midpoint = (
        center
        + (min(alongs) + max(alongs)) / 2 * axis
        + _PLATFORM_LATERAL_SHIFT_FRACTION * lateral * normal
    )
    return midpoint, half_length


def _portal_approach_headings(G, portal_edges):
    """Return ``{portal: [(unit heading into the zone, route count), ...]}``."""
    headings: dict[int, list[tuple[np.ndarray, int]]] = {}
    for (portal, outer, key), routes in sorted(portal_edges.items()):
        if G.has_edge(outer, portal, key):
            coords = G[outer][portal][key]["geom"].coords
        else:
            coords = list(reversed(G[portal][outer][key]["geom"].coords))
        geom = LineString(coords)
        back = geom.interpolate(max(0.0, geom.length - _PORTAL_HEADING_LOOKBACK_M))
        heading = np.array(geom.coords[-1]) - np.array([back.x, back.y])
        norm = float(np.linalg.norm(heading))
        if norm > _AXIS_NORM_EPS:
            headings.setdefault(portal, []).append((heading / norm, len(routes)))
    return headings


def _rail_aligned_platform(
    G, U, zone, portal_xy, portal_routes, p_rail, center, max_half_length
):
    """Return ``(axis, midpoint, half_length, east, west)`` along the incoming rail corridor.

    The east end faces the portal with the most routes. Portals beside the midpoint go to
    whichever end has fewer routes.
    """
    p_major = max(
        portal_xy,
        key=lambda p: (len(portal_routes[p]), math.dist(portal_xy[p], center)),
    )
    to_major = portal_xy[p_major] - center
    major_dist = float(np.linalg.norm(to_major))
    if major_dist < _AXIS_NORM_EPS:
        return None
    axis = to_major / major_dist
    ext = next((nb for nb in U.neighbors(p_rail) if nb not in zone), None)
    if ext is not None and G.has_edge(ext, p_rail):
        geom = G[ext][p_rail][next(iter(G[ext][p_rail]))]["geom"]
        back = geom.interpolate(max(0.0, geom.length - _RAIL_HEADING_LOOKBACK_M))
        end = geom.interpolate(geom.length)
        rail = np.array([end.x - back.x, end.y - back.y])
        rail_len = float(np.linalg.norm(rail))
        if rail_len > _AXIS_NORM_EPS:
            axis = rail / rail_len
            if float(np.dot(axis, to_major)) < 0:
                axis = -axis
    normal = np.array([-axis[1], axis[0]])
    midpoint, half_length = _place_platform(
        portal_xy.values(), center, axis, float(np.dot(to_major, normal)), max_half_length
    )

    east, west, beside = [], [], []
    for p, xy in portal_xy.items():
        along = float(np.dot(xy - midpoint, axis))
        across = float(np.dot(xy - midpoint, normal))
        if abs(along) <= _PLATFORM_MID_BAND_FRACTION * half_length or abs(across) > abs(along):
            beside.append(p)
        else:
            (east if along > 0 else west).append(p)
    for p in beside:
        east_count = sum(len(portal_routes[q]) for q in east)
        west_count = sum(len(portal_routes[q]) for q in west)
        (east if east_count < west_count else west).append(p)
    return axis, midpoint, half_length, east, west


def _least_turning_platform(
    portal_xy: Mapping[int, np.ndarray],
    headings: Mapping[int, Sequence[tuple[np.ndarray, int]]],
    thru_pairs: Collection[tuple[int, int]],
    center: np.ndarray,
    max_half_length: float,
):
    """Return ``(axis, midpoint, half_length, east, west)`` for the straightest platform.

    Tries every split of the portals into two ends, aligning the platform with the line
    between the centroids of the two groups. The winner has the smallest total turn,
    summed over routes, from the street approach through the platform end to its
    midpoint, so that no approach has to double back to reach its end. Splits that put
    both portals of a through-running route on one end are skipped. Returns ``None``
    when no split is usable.
    """
    first, *others = sorted(portal_xy)
    best = None
    for size in range(len(others)):
        for mates in combinations(others, size):
            west = [first, *mates]
            east = [p for p in others if p not in mates]
            if any((a in west) == (b in west) for a, b in thru_pairs):
                continue
            west_mid = np.mean([portal_xy[p] for p in west], axis=0)
            axis = np.mean([portal_xy[p] for p in east], axis=0) - west_mid
            norm = float(np.linalg.norm(axis))
            if norm <= _AXIS_NORM_EPS:
                continue
            axis = axis / norm
            lateral = float(np.dot(west_mid - center, (-axis[1], axis[0])))
            midpoint, half_length = _place_platform(
                portal_xy.values(), center, axis, lateral, max_half_length
            )
            total_turn = 0.0
            for side, inward in ((west, axis), (east, -axis)):
                end = midpoint - half_length * inward
                for p in side:
                    to_end = end - portal_xy[p]
                    for heading, n_routes in headings.get(p, ()):
                        total_turn += n_routes * (
                            _turn_angle(heading, to_end) + _turn_angle(to_end, inward)
                            if float(np.linalg.norm(to_end)) > _AXIS_NORM_EPS
                            else _turn_angle(heading, inward)
                        )
            if best is None or total_turn < best[0] - _AXIS_NORM_EPS:
                best = (total_turn, axis, midpoint, half_length, east, west)
    return None if best is None else best[1:]


def collapseClutterTerminalLoops(
    G,
    paths,
    schedule=None,
    *,
    pixel_size: float,
    lineage: EdgeLineage | None = None,
):
    """Collapse shared terminal loops that are too small to read at *pixel_size* (m/px).

    :func:`collapseTerminalStations` sizes terminals in ground metres, so a
    larger one-way loop, or one shared by only two of a Zoom Band's routes,
    survives into coarse bands where it draws as forks poking out of the station
    pill. Such loops become an inline hub on the street spine, without a station
    stub. Fine bands, where the pixel limit is within the ground-metre limit
    already applied, are returned unchanged.
    """
    max_perimeter = min(
        _CLUTTER_LOOP_MAX_PERIMETER_PX * pixel_size, _CLUTTER_LOOP_MAX_PERIMETER_M
    )
    if max_perimeter <= _TERMINAL_LOOP_MAX_PERIMETER_M:
        return G, paths
    return collapseTerminalStations(
        G,
        paths,
        schedule,
        minRoutes=_CLUTTER_LOOP_MIN_ROUTES,
        # No node on a loop is further than half its perimeter from a terminal on it.
        localRadius=max_perimeter / 2,
        maxCyclePerimeter=max_perimeter,
        minOffsetForT=None,
        lineage=lineage,
    )


def trimThroughRouteSpurs(
    G,
    paths,
    schedule=None,
    *,
    maxLength: float,
    lineage: EdgeLineage | None = None,
):
    """End trips on the street when their route only dips into a terminal and carries on.

    :func:`pruneSpuriousReversals` runs a trip straight past a terminal driveway shorter
    than its ``minTurnaroundLength``. A route whose trips end in the terminal, arriving
    from one side and leaving towards the other, never doubles back within one trip and
    so keeps the driveway (e.g. GRT 203 at Cambridge Centre). Dead-end driveways up to
    *maxLength* metres are removed when at least one route uses them that way. Street-level
    bands, where *maxLength* is small, are returned unchanged.
    """
    if maxLength <= _STREET_LEVEL_SPUR_MAX_LENGTH_M:
        return G, paths
    shape_to_routes = _build_shape_to_routes(schedule)
    U = nx.Graph()
    for path in paths.values():
        U.add_edges_from((u, v) for u, v, _ in path)

    # {(tip, base): {route: nodes its trips come from or go to beyond the base}}
    onward: dict[tuple[int, int], dict[str, set[int]]] = {}
    for sid, path in paths.items():
        if len(path) < _MIN_SPUR_TRIP_EDGES:
            continue
        for (tip, base), beyond in (
            (path[0][:2], path[1][1]),
            ((path[-1][1], path[-1][0]), path[-2][0]),
        ):
            for route in shape_to_routes.get(sid, {sid}):
                onward.setdefault((tip, base), {}).setdefault(route, set()).add(beyond)

    spurs: set[CanonicalEdge] = set()
    for (tip, base), by_route in onward.items():
        if U.degree(tip) != 1 or all(len(nodes) == 1 for nodes in by_route.values()):
            continue
        edges = {
            canonical_edge(u, v, k): data["geom"].length
            for u, v, k, data in G.edges(tip, keys=True, data=True)
            if v == base
        } | {
            canonical_edge(u, v, k): data["geom"].length
            for u, v, k, data in G.in_edges(tip, keys=True, data=True)
            if u == base
        }
        if max(edges.values()) < maxLength:
            spurs.update(edges)
    # A trip that never leaves the driveway would vanish with it.
    for path in paths.values():
        edges = {canonical_edge(*e) for e in path}
        if edges <= spurs:
            spurs -= edges
    if not spurs:
        return G, paths

    G = G.copy()
    cleaned_paths = {
        sid: [e for e in path if canonical_edge(*e) not in spurs] for sid, path in paths.items()
    }
    G.remove_edges_from([e for e in G.edges(keys=True) if canonical_edge(*e) in spurs])
    G.remove_nodes_from(list(nx.isolates(G)))
    if lineage is not None:
        lineage.compose_step({edge: () for edge in spurs})
    return G, cleaned_paths


def collapseSingleEntranceTerminals(
    G,
    paths,
    schedule=None,
    *,
    lineage: EdgeLineage | None = None,
):
    """Collapse larger terminal loops that every route enters and leaves by one street.

    A bundle of routes needs far more room to turn than one bus, so it folds over
    itself on a one-way loop that :func:`collapseTerminalStations` considers large
    enough to draw (e.g. Hwy 407 Bus Terminal). With a single entrance the loop links
    nothing else, so it can shrink onto the entrance without disconnecting a route.
    """
    return collapseTerminalStations(
        G,
        paths,
        schedule,
        minServingRoutes=_SINGLE_ENTRANCE_LOOP_MIN_ROUTES,
        # No node on a loop is further than half its perimeter from a terminal on it.
        localRadius=_SINGLE_ENTRANCE_LOOP_MAX_PERIMETER_M / 2,
        maxCyclePerimeter=_SINGLE_ENTRANCE_LOOP_MAX_PERIMETER_M,
        maxPortals=1,
        lineage=lineage,
    )


def _absorb_path_excursions(U, paths, zone, max_length):
    """Return *zone* grown by the short trips that paths make out of it and back.

    Buses often leave a terminal by one driveway and re-enter by another a few metres
    along. If that link stays outside the zone, both driveways become portals, and every
    route on it is drawn leaving the platform and doubling straight back.
    """
    zone = set(zone)
    changed = True
    while changed:
        changed = False
        for path in paths:
            outside: list[int] | None = None  # nodes since the path last left the zone
            length = 0.0
            for u, v, _ in path:
                if u in zone:
                    outside, length = [], 0.0
                if outside is None:
                    continue
                length += U[u][v]["length"]
                if v not in zone:
                    outside.append(v)
                elif outside and length <= max_length:
                    zone.update(outside)
                    changed = True
    return zone


def collapseMultiPortalTerminals(
    G,
    paths,
    schedule=None,
    minRoutes=9,
    minPortals=3,
    clusterDist=180.0,
    euclidClusterDist=80.0,
    localRadius=250.0,
    maxCyclePerimeter=900.0,
    adjCyclePerimeter=400.0,
    spurRadius=60.0,
    platformHalfLength=100.0,
    closePortalDist=55.0,
    maxExcursionLength=_TERMINAL_EXCURSION_MAX_LENGTH_M,
    *,
    lineage: EdgeLineage | None = None,
):
    """Collapse multi-portal all-terminating transit hubs into a mated parallel platform.

    Large multi-portal bus/rail interchanges (e.g. Fairway Station) often have
    buses looping around mall perimeter roads to reach separate bays, creating
    dense crossing webs. When a compact multi-cycle terminal complex has at
    least *minRoutes* terminating routes, at least *minPortals* boundary portals,
    and zero through-running shapes, this replaces the interior with a three-node
    parallel platform ``W -- M -- E``. The platform follows the incoming rail
    corridor when there is one, and otherwise the axis that makes the approaching
    routes turn least.
    Routes from opposite sides of the hub meet head-to-head at midpoint ``M``.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    shape_to_routes = _build_shape_to_routes(schedule)
    rail_routes: set[str] = set()
    if (
        schedule is not None
        and getattr(schedule, "routes", None) is not None
        and not schedule.routes.empty
        and "route_type" in schedule.routes.columns
    ):
        for row in schedule.routes[["route_id", "route_type"]].dropna().itertuples(index=False):
            try:
                if int(row.route_type) in (0, 1, 2):
                    rail_routes.add(str(row.route_id))
            except (TypeError, ValueError):
                pass

    U = _build_undirected_road_graph(G)

    term_routes_at_node: dict[int, set[str]] = {}
    for sid, p in cleaned_paths.items():
        if not p:
            continue
        routes = shape_to_routes.get(sid, {sid})
        for node in (p[0][0], p[-1][1]):
            if node in U:
                term_routes_at_node.setdefault(node, set()).update(routes)

    term_nodes = list(term_routes_at_node)
    cluster_g = nx.Graph()
    cluster_g.add_nodes_from(term_nodes)
    for n in term_nodes:
        dists = nx.single_source_dijkstra_path_length(
            U, n, cutoff=clusterDist, weight="length"
        )
        for m in dists:
            if m in term_routes_at_node and m > n:
                cluster_g.add_edge(n, m)
    if euclidClusterDist > 0:
        for i in range(len(term_nodes)):
            n = term_nodes[i]
            xn, yn = G.nodes[n]["x"], G.nodes[n]["y"]
            for j in range(i + 1, len(term_nodes)):
                m = term_nodes[j]
                if math.hypot(xn - G.nodes[m]["x"], yn - G.nodes[m]["y"]) <= euclidClusterDist:
                    cluster_g.add_edge(n, m)

    def _add_bi_edge(u: int, v: int) -> None:
        p1 = (G.nodes[u]["x"], G.nodes[u]["y"])
        p2 = (G.nodes[v]["x"], G.nodes[v]["y"])
        ls1 = LineString([p1, p2])
        ls2 = LineString([p2, p1])
        G.add_edge(u, v, key=0, geom=ls1, length=ls1.length, terminal=False)
        G.add_edge(v, u, key=0, geom=ls2, length=ls2.length, terminal=False)

    next_id = max((n for n in G.nodes if isinstance(n, int)), default=0) + 1
    collapsed_nodes: set[int] = set()

    for comp in nx.connected_components(cluster_g):
        comp_routes = set()
        for n in comp:
            comp_routes |= term_routes_at_node[n]
        if len(comp_routes) < minRoutes:
            continue

        near: set[int] = set()
        for n in comp:
            if n in U:
                dists = nx.single_source_dijkstra_path_length(
                    U, n, cutoff=localRadius, weight="length"
                )
                near.update(dists)
        sub = U.subgraph(near)
        all_cycles = []
        for cyc in nx.minimum_cycle_basis(sub, weight="length"):
            # Skip surrounding city blocks that span 2+ external 4-way street intersections
            # (non-terminal nodes with 2+ arterial approaches outside the local neighborhood).
            ext_intersections = [
                n
                for n in cyc
                if n not in comp
                and sum(1 for nbr in U.neighbors(n) if nbr not in sub) >= 2
            ]
            if len(ext_intersections) >= 2:
                continue
            perim = sum(
                U[a][b]["length"] for a, b in zip(cyc, cyc[1:] + [cyc[0]])
            )
            all_cycles.append((cyc, perim))
        cycles = [
            cyc
            for cyc, perim in all_cycles
            if perim <= maxCyclePerimeter and (set(cyc) & comp)
        ]
        if not cycles:
            continue

        zone: set[int] = set()
        for cyc in cycles:
            zone.update(cyc)
        # Absorb adjacent small perimeter loops sharing an edge/2+ nodes with the zone
        # (e.g. driveway entrance triangles at mall corners).
        changed_zone = True
        while changed_zone:
            changed_zone = False
            for cyc, perim in all_cycles:
                cset = set(cyc)
                if perim <= adjCyclePerimeter and not (cset <= zone) and len(cset & zone) >= 2:
                    zone.update(cset)
                    changed_zone = True

        # Include clustered terminal spurs (e.g. adjacent rail platforms connected back
        # at a perimeter road) and short dead-end spurs attached to the zone.
        for max_r, only_comp in ((clusterDist, True), (spurRadius, False)):
            for n in list(near):
                if n in zone or n not in sub:
                    continue
                if only_comp and n not in comp:
                    continue
                if not only_comp and n not in comp and U.degree(n) > 2:
                    continue
                best_path = None
                for z in zone:
                    if z not in sub:
                        continue
                    try:
                        sp = nx.shortest_path(sub, n, z, weight="length")
                        sp_len = sum(U[a][b]["length"] for a, b in zip(sp[:-1], sp[1:]))
                        if sp_len <= max_r and (
                            best_path is None or sp_len < best_path[0]
                        ):
                            best_path = (sp_len, sp)
                    except nx.NetworkXNoPath:
                        pass
                if best_path is not None:
                    # Only absorb non-terminal nodes if they form a dead-end spur (no outside nbrs).
                    if n in comp or all(
                        nbr in zone or nbr in best_path[1] or U.degree(nbr) <= 2
                        for nbr in U.neighbors(n)
                    ):
                        zone.update(best_path[1])

        zone = _absorb_path_excursions(
            U, paths.values(), zone, maxExcursionLength
        )

        for zcomp in list(nx.connected_components(U.subgraph(zone))):
            if zcomp & collapsed_nodes or not (zcomp <= set(G.nodes)):
                continue
            z_routes = set()
            for n in zcomp:
                z_routes |= term_routes_at_node.get(n, set())
            if len(z_routes) < minRoutes:
                continue

            portals = sorted(
                n for n in zcomp if any(nbr not in zcomp for nbr in U.neighbors(n))
            )
            if len(portals) < minPortals:
                continue
            interior = zcomp - set(portals)
            if not interior:
                continue

            # Collect portal routes and any through-running portal pairs.
            # Through-running shapes are allowed only if every traversal enters
            # and exits on opposite ends of the mated platform (checked below).
            thru_pairs: list[tuple[int, int]] = []
            portal_routes: dict[int, set[str]] = {p: set() for p in portals}
            portal_edges: dict[tuple[int, int, int], set[str]] = {}
            for sid, path in cleaned_paths.items():
                if not path:
                    continue
                nodes = [path[0][0]] + [e[1] for e in path]
                if not (set(nodes) & zcomp):
                    continue
                if nodes[0] not in zcomp and nodes[-1] not in zcomp:
                    idx_t = 0
                    m_t = len(path)
                    while idx_t < m_t:
                        if path[idx_t][0] in zcomp and path[idx_t][1] in zcomp:
                            s_p = path[idx_t][0]
                            j_t = idx_t
                            while (
                                j_t < m_t
                                and path[j_t][0] in zcomp
                                and path[j_t][1] in zcomp
                            ):
                                j_t += 1
                            e_p = path[j_t - 1][1]
                            thru_pairs.append((s_p, e_p))
                            idx_t = j_t
                        else:
                            idx_t += 1
                rset = shape_to_routes.get(sid, {sid})
                for u, v, k in path:
                    if u in zcomp and v not in zcomp and u in portal_routes:
                        portal_routes[u].update(rset)
                        portal_edges.setdefault((u, v, k), set()).update(rset)
                    elif v in zcomp and u not in zcomp and v in portal_routes:
                        portal_routes[v].update(rset)
                        portal_edges.setdefault((v, u, k), set()).update(rset)

            # Keep only portals actually used by matched routes.
            active_portals = [p for p in portals if portal_routes[p]]
            if len(active_portals) < minPortals:
                continue

            z_terms = [n for n in zcomp if n in term_routes_at_node]
            cx = sum(G.nodes[n]["x"] for n in z_terms) / len(z_terms)
            cy = sum(G.nodes[n]["y"] for n in z_terms) / len(z_terms)

            center = np.array([cx, cy])
            portal_xy = {
                p: np.array([G.nodes[p]["x"], G.nodes[p]["y"]]) for p in active_portals
            }
            rail_portals = [p for p in active_portals if portal_routes[p] & rail_routes]
            if rail_portals:
                layout = _rail_aligned_platform(
                    G,
                    U,
                    zcomp,
                    portal_xy,
                    portal_routes,
                    rail_portals[0],
                    center,
                    platformHalfLength,
                )
            else:
                layout = _least_turning_platform(
                    portal_xy,
                    _portal_approach_headings(G, portal_edges),
                    thru_pairs,
                    center,
                    platformHalfLength,
                )
            if layout is None:
                continue
            axis, midpoint, half_len, east_portals, west_portals = layout
            if not east_portals or not west_portals:
                continue
            m_x, m_y = midpoint
            w_x, w_y = midpoint - half_len * axis
            e_x, e_y = midpoint + half_len * axis

            # Reject hubs where any through-running shape enters and exits on the
            # same end of the platform (which would create a U-turn at M).
            east_set = set(east_portals)
            if any((s_p in east_set) == (e_p in east_set) for s_p, e_p in thru_pairs):
                continue

            collapsed_nodes.update(zcomp)
            internal_edges = [
                (u, v, k)
                for u, v, k in G.edges(keys=True)
                if u in zcomp and v in zcomp
            ]
            G.remove_edges_from(internal_edges)
            G.remove_nodes_from(interior)

            w_node, m_node, e_node = next_id, next_id + 1, next_id + 2
            next_id += 3
            G.add_node(w_node, x=w_x, y=w_y)
            G.add_node(m_node, x=m_x, y=m_y)
            G.add_node(e_node, x=e_x, y=e_y)
            _add_bi_edge(w_node, m_node)
            _add_bi_edge(m_node, e_node)

            portal_route: dict[int, list[tuple[int, int, int]]] = {}
            for side_portals, end_node in ((west_portals, w_node), (east_portals, e_node)):
                # Chain closely-spaced same-side portals (e.g. adjacent bus & rail entries)
                # through the rail/closer portal to avoid acute star angles at end_node.
                direct = list(side_portals)
                chained: dict[int, int] = {}
                for p in list(direct):
                    if p in chained or p in rail_portals:
                        continue
                    best_host = None
                    best_d = closePortalDist
                    for q in direct:
                        if q == p or q in chained:
                            continue
                        d_pq = math.hypot(
                            G.nodes[p]["x"] - G.nodes[q]["x"],
                            G.nodes[p]["y"] - G.nodes[q]["y"],
                        )
                        if d_pq < best_d:
                            # Prefer chaining onto a rail portal or a portal closer to end_node.
                            d_p_end = math.hypot(
                                G.nodes[p]["x"] - G.nodes[end_node]["x"],
                                G.nodes[p]["y"] - G.nodes[end_node]["y"],
                            )
                            d_q_end = math.hypot(
                                G.nodes[q]["x"] - G.nodes[end_node]["x"],
                                G.nodes[q]["y"] - G.nodes[end_node]["y"],
                            )
                            if q in rail_portals or d_q_end < d_p_end:
                                best_d = d_pq
                                best_host = q
                    if best_host is not None:
                        chained[p] = best_host

                for p in side_portals:
                    if p in chained:
                        host = chained[p]
                        _add_bi_edge(p, host)
                        portal_route[p] = [
                            (p, host, 0),
                            (host, end_node, 0),
                            (end_node, m_node, 0),
                        ]
                    else:
                        _add_bi_edge(p, end_node)
                        portal_route[p] = [(p, end_node, 0), (end_node, m_node, 0)]

            step_map: dict[CanonicalEdge, list[tuple[CanonicalEdge, int]]] = (
                {canonical_edge(u, v, k): [] for u, v, k in internal_edges}
                if lineage is not None
                else {}
            )
            for sid, path in cleaned_paths.items():
                if not path or not any(u in zcomp or v in zcomp for u, v, _ in path):
                    continue
                new_p = []
                idx = 0
                m = len(path)
                while idx < m:
                    u, v, k = path[idx]
                    if u in zcomp and v in zcomp:
                        run_start = u
                        j = idx
                        while j < m and path[j][0] in zcomp and path[j][1] in zcomp:
                            j += 1
                        run_end = path[j - 1][1]
                        starts_in = idx == 0
                        ends_in = j == m
                        if starts_in and not ends_in and run_end in portal_route:
                            repl = [
                                (b, a, k0)
                                for a, b, k0 in reversed(portal_route[run_end])
                            ]
                        elif ends_in and not starts_in and run_start in portal_route:
                            repl = list(portal_route[run_start])
                        elif not starts_in and not ends_in:
                            if run_start in portal_route and run_end in portal_route:
                                repl = list(portal_route[run_start]) + [
                                    (b, a, k0)
                                    for a, b, k0 in reversed(portal_route[run_end])
                                ]
                            else:
                                repl = []
                        else:
                            repl = []
                        if lineage is not None:
                            _record_run_lineage(step_map, path[idx:j], repl)
                        new_p.extend(repl)
                        idx = j
                    else:
                        new_p.append((u, v, k))
                        idx += 1
                cleaned_paths[sid] = new_p
            if lineage is not None:
                lineage.compose_step(step_map)

    return G, cleaned_paths


def collapseRoundabouts(
    G,
    paths,
    roundabouts,
    bufferRadius=15.0,
    maxApproaches=4,
    flareMargin=15.0,
    *,
    lineage: EdgeLineage | None = None,
):
    """Collapse roundabout Voronoi skeleton interiors into single hub intersections.

    The medial-axis skeleton of a buffered roundabout often contains multiple
    short angled edges and dead-end spurs inside the roundabout footprint.
    Replacing every node inside each filled, buffered roundabout polygon with
    a single centroid hub — and trimming each approaching edge at the
    roundabout boundary so it connects cleanly to the hub — eliminates short
    interior stubs and lets :func:`mergeColinearPassthroughs` straighten
    two-way through corridors across roundabouts.

    Approach-flare Y-junctions that sit just outside the buffered roundabout
    polygon (within *flareMargin* metres) and connect to at least two interior
    nodes are absorbed into the roundabout interior before collapsing.

    Roundabouts with more than *maxApproaches* distinct transit approaches are
    skipped to avoid creating high-degree acute-angle star junctions.
    """
    if not roundabouts:
        return G, paths

    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    rb_union = unary_union([ls.buffer(bufferRadius) for ls in roundabouts])
    if rb_union.is_empty:
        return G, cleaned_paths
    if rb_union.geom_type == "Polygon":
        rb_polys = [rb_union]
    elif rb_union.geom_type == "MultiPolygon":
        rb_polys = list(rb_union.geoms)
    else:
        rb_polys = [g for g in getattr(rb_union, "geoms", []) if g.geom_type == "Polygon"]

    next_id = max((n for n in G.nodes if isinstance(n, int)), default=0) + 1

    for poly in rb_polys:
        filled = Polygon(poly.exterior)
        in_all = {
            n
            for n, d in G.nodes(data=True)
            if filled.contains(Point(d["x"], d["y"]))
        }
        if not in_all:
            continue

        used_nodes: set[int] = set()
        used_edges: set[tuple[int, int]] = set()
        term_nodes: set[int] = set()
        for p in cleaned_paths.values():
            if not p:
                continue
            term_nodes.add(p[0][0])
            term_nodes.add(p[-1][1])
            for u, v, _ in p:
                used_nodes.add(u)
                used_nodes.add(v)
                used_edges.add((min(u, v), max(u, v)))

        used_in = in_all & used_nodes
        if not used_in or (used_in & term_nodes):
            continue

        # Absorb nearby approach-flare Y-junctions that sit just outside the
        # buffered roundabout footprint but connect to >=2 interior nodes.
        while flareMargin > 0:
            nbr_counts: dict[int, int] = {}
            for p in used_in:
                for nbr in set(G.successors(p)) | set(G.predecessors(p)):
                    if nbr in in_all or nbr in term_nodes:
                        continue
                    if (min(p, nbr), max(p, nbr)) not in used_edges:
                        continue
                    nbr_counts[nbr] = nbr_counts.get(nbr, 0) + 1
            absorbed = {
                nbr
                for nbr, cnt in nbr_counts.items()
                if cnt >= 2
                and filled.distance(Point(G.nodes[nbr]["x"], G.nodes[nbr]["y"]))
                <= flareMargin
            }
            if not absorbed:
                break
            in_all |= absorbed
            used_in |= absorbed

        approaches: dict[int, LineString] = {}
        conflict = False
        for p in used_in:
            for nbr in set(G.successors(p)) | set(G.predecessors(p)):
                if nbr in in_all:
                    continue
                if (min(p, nbr), max(p, nbr)) not in used_edges:
                    continue
                if nbr in approaches:
                    conflict = True
                    break
                if G.has_edge(nbr, p):
                    k0 = next(iter(G[nbr][p]))
                    g = G[nbr][p][k0]["geom"]
                else:
                    k0 = next(iter(G[p][nbr]))
                    g = LineString(list(reversed(G[p][nbr][k0]["geom"].coords)))
                approaches[nbr] = g
            if conflict:
                break

        if conflict or len(approaches) < 2 or len(approaches) > maxApproaches:
            continue

        # Skip roundabouts where any path makes a U-turn (exiting back out its entry approach).
        has_uturn = False
        for p in cleaned_paths.values():
            i = 0
            m = len(p)
            while i < m:
                if p[i][0] not in in_all and p[i][1] in in_all:
                    entry = p[i][0]
                    j = i + 1
                    while j < m and p[j][1] in in_all:
                        j += 1
                    if j >= m or p[j][1] == entry:
                        has_uturn = True
                        break
                    i = j + 1
                else:
                    i += 1
            if has_uturn:
                break
        if has_uturn:
            continue

        cx, cy = float(filled.centroid.x), float(filled.centroid.y)
        hub = next_id
        next_id += 1
        step_map: dict[CanonicalEdge, list[tuple[CanonicalEdge, int]]] = (
            {
                canonical_edge(u, v, k): []
                for u, v, k in G.edges(keys=True)
                if u in in_all or v in in_all
            }
            if lineage is not None
            else {}
        )
        G.remove_nodes_from(in_all)
        G.add_node(hub, x=cx, y=cy)

        for out_nbr, g in approaches.items():
            coords = list(g.coords)
            outside = [coords[0]]
            for pt in coords[1:]:
                if filled.contains(Point(pt)):
                    break
                outside.append(pt)
            new_coords = outside + [(cx, cy)]
            ls_in = LineString(new_coords)
            ls_out = LineString(list(reversed(new_coords)))
            G.add_edge(out_nbr, hub, key=0, geom=ls_in, length=ls_in.length, terminal=False)
            G.add_edge(hub, out_nbr, key=0, geom=ls_out, length=ls_out.length, terminal=False)

        for sid, p in cleaned_paths.items():
            if not p or not any(u in in_all or v in in_all for u, v, _ in p):
                continue
            new_p = []
            i = 0
            m = len(p)
            while i < m:
                if p[i][0] not in in_all and p[i][1] in in_all:
                    entry = p[i][0]
                    j = i + 1
                    while j < m and p[j][1] in in_all:
                        j += 1
                    exit_node = p[j][1]
                    if lineage is not None:
                        _record_run_lineage(step_map, [p[i]], [(entry, hub, 0)])
                        _record_run_lineage(step_map, [p[j]], [(hub, exit_node, 0)])
                        if j > i + 1:
                            _record_run_lineage(
                                step_map, p[i + 1 : j], [(entry, hub, 0), (hub, exit_node, 0)]
                            )
                    new_p.append((entry, hub, 0))
                    new_p.append((hub, exit_node, 0))
                    i = j + 1
                else:
                    new_p.append(p[i])
                    i += 1
            cleaned_paths[sid] = new_p
        if lineage is not None:
            lineage.compose_step(step_map)

    return G, cleaned_paths



def normalize_topology(
    G,
    paths,
    schedule=None,
    *,
    raw_linestrings=None,
    clean_linestrings=None,
    roundabouts=None,
    pixel_size: float | None = None,
    track_lineage: bool = False,
):
    """Run the full post-matching Road Topology normalization pipeline in order.

    When *pixel_size* (m/px) is supplied, visual-clutter thresholds scale with
    screen pixels (with upper caps) while physical-infrastructure thresholds
    (terminal complexes and roundabouts) remain fixed in ground metres. Terminal
    loops left over that are too small to read at that scale are collapsed too.
    When *track_lineage* is ``True``, returns ``(G, paths, EdgeLineage)``.
    """
    lineage = EdgeLineage() if track_lineage else None
    if pixel_size is None:
        rev_max_dist, rev_min_len = 40.0, 80.0
        micro_min_len, micro_max_len, micro_lat_jog = 15.0, 40.0, 6.0
        stair_total, stair_seg, stair_perp = 450.0, 150.0, 40.0
        unpinch_max_len = 30.0
        bypass_min, bypass_max, bypass_mid = 50.0, 300.0, 45.0
        bypass_slack, bypass_chord, bypass_perp = 60.0, 20.0, 15.0
    else:
        px = float(pixel_size)
        rev_max_dist = min(11.5 * px, 250.0)
        rev_min_len = min(23.0 * px, 500.0)
        micro_min_len = min(4.3 * px, 94.0)
        micro_max_len = min(11.5 * px, 250.0)
        micro_lat_jog = min(1.7 * px, 38.0)
        stair_total = min(130.0 * px, 2500.0)
        stair_seg = min(43.0 * px, 1000.0)
        stair_perp = min(11.5 * px, 250.0)
        unpinch_max_len = min(8.6 * px, 200.0)
        bypass_min = min(14.5 * px, 335.0)
        bypass_max = min(86.0 * px, 2000.0)
        bypass_mid = min(13.0 * px, 300.0)
        bypass_slack = min(17.0 * px, 400.0)
        bypass_chord = min(5.8 * px, 135.0)
        bypass_perp = min(4.3 * px, 100.0)

    if clean_linestrings is not None:
        paths = pruneSpuriousReversals(
            paths,
            G,
            clean_linestrings,
            maxDistToTurnaround=rev_max_dist,
            minTurnaroundLength=rev_min_len,
        )
    G, paths = mergeColinearPassthroughs(
        G,
        paths,
        mergeMicroStubs=False,
        stairstepMaxTotalLen=stair_total,
        stairstepMaxSegLen=stair_seg,
        stairstepMaxPerpDev=stair_perp,
        lineage=lineage,
    )
    if raw_linestrings is not None and clean_linestrings is not None:
        G, paths = prunePathEndDefects(
            G, paths, raw_linestrings, clean_linestrings, lineage=lineage
        )
    # Use inline hubs on the street spine rather than synthetic T-junction pull-off stubs.
    G, paths = collapseTerminalStations(
        G, paths, schedule, minOffsetForT=None, lineage=lineage
    )
    G, paths = collapseMultiPortalTerminals(G, paths, schedule, lineage=lineage)
    G, paths = collapseSingleEntranceTerminals(G, paths, schedule, lineage=lineage)
    if pixel_size is not None:
        G, paths = collapseClutterTerminalLoops(
            G, paths, schedule, pixel_size=float(pixel_size), lineage=lineage
        )
        G, paths = trimThroughRouteSpurs(
            G, paths, schedule, maxLength=rev_min_len, lineage=lineage
        )
    if roundabouts:
        G, paths = collapseRoundabouts(G, paths, roundabouts, lineage=lineage)
    G, paths = unpinchParallelCorridorBridges(
        G, paths, maxBridgeLength=unpinch_max_len, lineage=lineage
    )
    G, paths = collapseParallelTransitBypasses(
        G,
        paths,
        schedule,
        minLength=bypass_min,
        maxLength=bypass_max,
        maxMidDist=bypass_mid,
        altLenSlack=bypass_slack,
        straightenMinChord=bypass_chord,
        straightenMaxPerp=bypass_perp,
        lineage=lineage,
    )
    G, paths = mergeColinearPassthroughs(
        G,
        paths,
        microMinLen=micro_min_len,
        microMaxLen=micro_max_len,
        microLatJog=micro_lat_jog,
        stairstepMaxTotalLen=stair_total,
        stairstepMaxSegLen=stair_seg,
        stairstepMaxPerpDev=stair_perp,
        lineage=lineage,
    )
    if track_lineage:
        return G, paths, lineage
    return G, paths
