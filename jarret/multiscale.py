"""Hybrid multi-scale Road Topology, signed edge provenance, and content-addressed cache."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pickle
import re
import tempfile
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import network_topology as nt
import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point

from .config import BandConfig, JarrettConfig, ResolvedTopologyConfig
from .corridors import pixel_size_for_zoom
from .log import band_log_context, format_duration
from .topology import (
    CanonicalEdge,
    EdgeLineage,
    _build_shape_to_routes,
    canonical_edge,
    directed_orientation,
    normalize_topology,
)

logger = logging.getLogger(__name__)

TOPOLOGY_CACHE_VERSION = 7
_BAND_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_HASH_LEN = 16
# Coordinate/parameter rounding precision for stable SHA-256 cache keys.
_HASH_COORD_DECIMALS = 6
# Finite-difference step cap (metres) and edge-length fraction for _unit_tangent.
_TANGENT_EPS_MAX_M = 2.0
_TANGENT_EPS_FRACTION = 0.1
# Numerical epsilons for zero-length guards, polyline vertex joining, and minimum overlap (metres).
_ZERO_LEN_EPS = 1e-9
_JOIN_COORD_TOL_M = 1e-6
_MIN_OVERLAP_M = 1e-3
_MIDPOINT_FACTOR = 0.5
_MIN_POLYLINE_VERTICES = 2


@dataclass(frozen=True)
class ProvenanceTarget:
    """One coarse Road Topology edge covered by a fine edge."""

    coarse_edge: CanonicalEdge
    orientation: int
    overlap_m: float


class ProvenanceSource(NamedTuple):
    """One fine Road Topology edge contributing to a coarse edge."""

    fine_edge: CanonicalEdge
    orientation: int
    overlap_m: float


class ProvenanceMap:
    """Bidirectional signed ``fine_edge <-> coarse_edge`` provenance map."""

    def __init__(
        self,
        fine_to_coarse: Mapping[CanonicalEdge, Sequence[ProvenanceTarget]] | None = None,
    ) -> None:
        f2c: dict[CanonicalEdge, tuple[ProvenanceTarget, ...]] = {}
        c2f_lists: dict[CanonicalEdge, list[ProvenanceSource]] = {}
        if fine_to_coarse is not None:
            for fine_edge, targets in fine_to_coarse.items():
                if not targets:
                    continue
                ordered = tuple(
                    sorted(
                        targets,
                        key=lambda t: (-t.overlap_m, t.coarse_edge, t.orientation),
                    )
                )
                f2c[fine_edge] = ordered
                for target in ordered:
                    c2f_lists.setdefault(target.coarse_edge, []).append(
                        ProvenanceSource(
                            fine_edge=fine_edge,
                            orientation=target.orientation,
                            overlap_m=target.overlap_m,
                        )
                    )
        self._fine_to_coarse = f2c
        self._coarse_to_fine: dict[CanonicalEdge, tuple[ProvenanceSource, ...]] = {
            ce: tuple(
                sorted(
                    sources,
                    key=lambda s: (-s.overlap_m, s.fine_edge, s.orientation),
                )
            )
            for ce, sources in c2f_lists.items()
        }

    def coarse_targets(self, fine_edge: CanonicalEdge) -> tuple[ProvenanceTarget, ...]:
        """Return coarse targets mapped from canonical *fine_edge*."""
        return self._fine_to_coarse.get(fine_edge, ())

    def fine_sources(self, coarse_edge: CanonicalEdge) -> tuple[ProvenanceSource, ...]:
        """Return fine source edges contributing to canonical *coarse_edge*."""
        return self._coarse_to_fine.get(coarse_edge, ())

    @property
    def fine_to_coarse(self) -> dict[CanonicalEdge, tuple[ProvenanceTarget, ...]]:
        """Return a shallow copy of the fine-to-coarse mapping."""
        return dict(self._fine_to_coarse)

    @property
    def coarse_to_fine(self) -> dict[CanonicalEdge, tuple[ProvenanceSource, ...]]:
        """Return a shallow copy of the coarse-to-fine mapping."""
        return dict(self._coarse_to_fine)

    def compose(self, lineage: EdgeLineage) -> ProvenanceMap:
        """Return a new :class:`ProvenanceMap` updated through normalization *lineage*."""
        remapped: dict[CanonicalEdge, list[ProvenanceTarget]] = {}
        for fine_edge, targets in self._fine_to_coarse.items():
            agg: dict[tuple[CanonicalEdge, int], float] = {}
            for target in targets:
                mapped = lineage.resolve(target.coarse_edge)
                if mapped is None:
                    key = (target.coarse_edge, target.orientation)
                    agg[key] = agg.get(key, 0.0) + target.overlap_m
                elif mapped:
                    share = target.overlap_m / len(mapped)
                    for new_edge, rel_ori in mapped:
                        key = (new_edge, target.orientation * rel_ori)
                        agg[key] = agg.get(key, 0.0) + share
            if agg:
                remapped[fine_edge] = [
                    ProvenanceTarget(coarse_edge=ce, orientation=ori, overlap_m=ov)
                    for (ce, ori), ov in agg.items()
                ]
        return ProvenanceMap(remapped)

    def __len__(self) -> int:
        return len(self._fine_to_coarse)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProvenanceMap):
            return NotImplemented
        return self._fine_to_coarse == other._fine_to_coarse


@dataclass(frozen=True)
class BandTopology:
    """Normalized Road Topology, matched paths, and optional provenance for one Zoom Band."""

    band_name: str
    graph: nx.MultiDiGraph
    paths: dict[str, list[tuple[int, int, int]]]
    provenance: ProvenanceMap | None


def _canonical_coords(ls: LineString) -> list[list[float]]:
    return [
        [round(float(x), _HASH_COORD_DECIMALS), round(float(y), _HASH_COORD_DECIMALS)]
        for x, y in ls.coords
    ]


def _canonical_topo_params(topo_m: ResolvedTopologyConfig) -> dict[str, float]:
    return {
        "thickness": round(float(topo_m.thickness), _HASH_COORD_DECIMALS),
        "min_inner_perimeter": round(float(topo_m.min_inner_perimeter), _HASH_COORD_DECIMALS),
        "turn_threshold": round(float(topo_m.turn_threshold), _HASH_COORD_DECIMALS),
        "scope": round(float(topo_m.scope), _HASH_COORD_DECIMALS),
        "merge_gap": round(float(topo_m.merge_gap), _HASH_COORD_DECIMALS),
        "increment": round(float(topo_m.increment), _HASH_COORD_DECIMALS),
        "carriageway_gap": round(float(topo_m.carriageway_gap), _HASH_COORD_DECIMALS),
    }


def _digest_payload(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:_HASH_LEN]


def compute_fine_hash(
    clean_linestrings: Mapping[str, LineString],
    raw_linestrings: Mapping[str, LineString] | None,
    roundabouts: Sequence[LineString],
    topo_m: ResolvedTopologyConfig,
    union_routes: Collection[str],
    *,
    cache_version: int = TOPOLOGY_CACHE_VERSION,
    nt_version: str | None = None,
) -> str:
    """Compute the content-addressed hash for ``fine_<hash>.pickle``."""
    raw_map = clean_linestrings if raw_linestrings is None else raw_linestrings
    payload = {
        "cache_version": int(cache_version),
        "nt_version": nt.__version__ if nt_version is None else str(nt_version),
        "clean_shapes": [
            [str(sid), _canonical_coords(clean_linestrings[sid])]
            for sid in sorted(clean_linestrings)
        ],
        "raw_shapes": [
            [str(sid), _canonical_coords(raw_map[sid])] for sid in sorted(raw_map)
        ],
        "roundabouts": sorted(_canonical_coords(rb) for rb in roundabouts),
        "topology": _canonical_topo_params(topo_m),
        "routes": sorted(str(r) for r in union_routes),
    }
    return _digest_payload(payload)


def compute_band_hash(
    fine_hash: str,
    topo_m: ResolvedTopologyConfig,
    band_routes: Collection[str],
    *,
    band_pixel_size: float | None = None,
    cache_version: int = TOPOLOGY_CACHE_VERSION,
    nt_version: str | None = None,
) -> str:
    """Compute the content-addressed hash for ``band_<name>_<hash>.pickle``."""
    payload: dict[str, object] = {
        "cache_version": int(cache_version),
        "nt_version": nt.__version__ if nt_version is None else str(nt_version),
        "fine_hash": str(fine_hash),
        "topology": _canonical_topo_params(topo_m),
        "routes": sorted(str(r) for r in band_routes),
    }
    if band_pixel_size is not None:
        payload["pixel_size"] = round(float(band_pixel_size), _HASH_COORD_DECIMALS)
    return _digest_payload(payload)


def _atomic_pickle_dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".pickle")
    try:
        with os.fdopen(fd, "wb") as fp:
            pickle.dump(obj, fp)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _band_slug(band_name: str) -> str:
    return _BAND_SLUG_RE.sub("_", band_name).strip("_") or "band"


class TopologyCache:
    """Content-addressed local pickle cache for fine and per-band Road Topologies."""

    def __init__(self, cache_dir: str | os.PathLike[str]) -> None:
        self.cache_dir = Path(cache_dir)

    def fine_path(self, fine_hash: str) -> Path:
        return self.cache_dir / f"fine_{fine_hash}.pickle"

    def band_path(self, band_name: str, band_hash: str) -> Path:
        return self.cache_dir / f"band_{_band_slug(band_name)}_{band_hash}.pickle"

    def load_fine(
        self, fine_hash: str
    ) -> tuple[nx.MultiDiGraph, dict[str, list[tuple[int, int, int]]]] | None:
        """Load cached ``(G_fine, paths_fine)``, or ``None`` on cache miss or corrupt file."""
        path = self.fine_path(fine_hash)
        if not path.exists():
            return None
        try:
            with open(path, "rb") as fp:
                loaded = pickle.load(fp)
            G, paths = loaded
        except (pickle.UnpicklingError, EOFError, ValueError, TypeError, OSError):
            return None
        return G, paths

    def save_fine(
        self,
        fine_hash: str,
        graph: nx.MultiDiGraph,
        paths: dict[str, list[tuple[int, int, int]]],
    ) -> Path:
        """Persist ``(G_fine, paths_fine)`` atomically under ``fine_<hash>.pickle``."""
        path = self.fine_path(fine_hash)
        _atomic_pickle_dump(path, (graph, paths))
        return path

    def load_band(
        self, band_name: str, band_hash: str
    ) -> tuple[nx.MultiDiGraph, dict[str, list[tuple[int, int, int]]], ProvenanceMap] | None:
        """Load cached ``(G_b, paths_b, provenance_b)``, or ``None`` on cache miss or corrupt file."""
        path = self.band_path(band_name, band_hash)
        if not path.exists():
            return None
        try:
            with open(path, "rb") as fp:
                loaded = pickle.load(fp)
            G, paths, provenance = loaded
        except (pickle.UnpicklingError, EOFError, ValueError, TypeError, OSError):
            return None
        return G, paths, provenance

    def save_band(
        self,
        band_name: str,
        band_hash: str,
        graph: nx.MultiDiGraph,
        paths: dict[str, list[tuple[int, int, int]]],
        provenance: ProvenanceMap,
    ) -> Path:
        """Persist ``(G_b, paths_b, provenance_b)`` atomically under ``band_<name>_<hash>.pickle``."""
        path = self.band_path(band_name, band_hash)
        _atomic_pickle_dump(path, (graph, paths, provenance))
        return path

    def clean(self) -> int:
        """Delete all cached ``fine_*.pickle`` and ``band_*.pickle`` files and return count."""
        if not self.cache_dir.exists():
            return 0
        removed = 0
        for pattern in ("fine_*.pickle", "band_*.pickle"):
            for entry in sorted(self.cache_dir.glob(pattern)):
                if entry.is_file():
                    entry.unlink()
                    removed += 1
        return removed


@dataclass(frozen=True)
class _FineEdgeSpan:
    fine_edge: CanonicalEdge
    dir_sign: int
    s_start: float
    s_end: float
    geom: LineString


def _unit_tangent(geom: LineString, dist: float) -> np.ndarray:
    length = float(geom.length)
    if length <= _ZERO_LEN_EPS:
        return np.array([1.0, 0.0], dtype=float)
    eps = min(_TANGENT_EPS_MAX_M, length * _TANGENT_EPS_FRACTION)
    d0 = max(0.0, min(length, dist) - eps)
    d1 = min(length, max(0.0, dist) + eps)
    if d1 - d0 <= _ZERO_LEN_EPS:
        d0, d1 = 0.0, length
    p0 = geom.interpolate(d0)
    p1 = geom.interpolate(d1)
    dx, dy = float(p1.x - p0.x), float(p1.y - p0.y)
    norm = math.hypot(dx, dy)
    if norm <= _ZERO_LEN_EPS:
        return np.array([1.0, 0.0], dtype=float)
    return np.array([dx / norm, dy / norm], dtype=float)


def _oriented_edge_geom(G: nx.MultiDiGraph, u: int, v: int, k: int) -> LineString:
    if G.has_edge(u, v, key=k):
        return G[u][v][k]["geom"]
    rev_geom = G[v][u][k]["geom"]
    return LineString(list(reversed(rev_geom.coords)))


def _build_fine_polyline_and_spans(
    G_fine: nx.MultiDiGraph,
    path: Sequence[tuple[int, int, int]],
) -> tuple[LineString | None, list[_FineEdgeSpan]]:
    coords: list[tuple[float, float]] = []
    spans: list[_FineEdgeSpan] = []
    s_cur = 0.0
    for u, v, k in path:
        geom = _oriented_edge_geom(G_fine, u, v, k)
        edge_len = float(geom.length)
        if edge_len <= _ZERO_LEN_EPS:
            continue
        pts = [(float(x), float(y)) for x, y in geom.coords]
        if not coords:
            coords.extend(pts)
        else:
            if math.hypot(pts[0][0] - coords[-1][0], pts[0][1] - coords[-1][1]) <= _JOIN_COORD_TOL_M:
                coords.extend(pts[1:])
            else:
                coords.extend(pts)
        spans.append(
            _FineEdgeSpan(
                fine_edge=canonical_edge(u, v, k),
                dir_sign=directed_orientation(u, v),
                s_start=s_cur,
                s_end=s_cur + edge_len,
                geom=geom,
            )
        )
        s_cur += edge_len
    if len(coords) < _MIN_POLYLINE_VERTICES or s_cur <= _ZERO_LEN_EPS:
        return None, []
    return LineString(coords), spans


def _interp_monotonic(anchors: Sequence[tuple[float, float]], s: float) -> float:
    if s <= anchors[0][0]:
        return anchors[0][1]
    if s >= anchors[-1][0]:
        return anchors[-1][1]
    for (s0, c0), (s1, c1) in zip(anchors[:-1], anchors[1:]):
        if s0 <= s <= s1:
            if s1 - s0 <= _ZERO_LEN_EPS:
                return c1
            t = (s - s0) / (s1 - s0)
            return c0 + t * (c1 - c0)
    return anchors[-1][1]


def _project_provenance(
    G_coarse_raw: nx.MultiDiGraph,
    detailed_matches: Mapping[str, nt.MatchedRoute],
    shape_spans: Mapping[str, list[_FineEdgeSpan]],
) -> ProvenanceMap:
    # Deduplicate across shapes by taking max overlap per (fine_edge, coarse_edge, orientation)
    # so multiple shapes sharing a fine edge never inflate overlap_m.
    agg: dict[tuple[CanonicalEdge, CanonicalEdge, int], float] = {}
    for sid, mr in detailed_matches.items():
        cpath = mr.path
        spans = shape_spans.get(sid)
        if not cpath or not spans:
            continue

        coarse_geoms: list[LineString] = []
        coarse_cum: list[float] = [0.0]
        for cu, cv, ck in cpath:
            cg = _oriented_edge_geom(G_coarse_raw, cu, cv, ck)
            coarse_geoms.append(cg)
            coarse_cum.append(coarse_cum[-1] + float(cg.length))
        coarse_total = coarse_cum[-1]
        if coarse_total <= _ZERO_LEN_EPS:
            continue

        shape_total = spans[-1].s_end
        raw_anchors: list[tuple[float, float]] = []
        for sm in mr.sample_matches:
            if sm.path_index is None or not (0 <= sm.path_index < len(cpath)):
                continue
            seg_len = float(coarse_geoms[sm.path_index].length)
            local_off = max(0.0, min(seg_len, float(sm.offset)))
            raw_anchors.append((float(sm.sample_distance), coarse_cum[sm.path_index] + local_off))
        raw_anchors.sort(key=lambda pair: pair[0])

        anchors: list[tuple[float, float]] = []
        prev_c = 0.0
        for s_val, c_val in raw_anchors:
            clamped_c = max(prev_c, c_val)
            prev_c = clamped_c
            if anchors and abs(s_val - anchors[-1][0]) <= _ZERO_LEN_EPS:
                anchors[-1] = (s_val, clamped_c)
            else:
                anchors.append((s_val, clamped_c))
        if not anchors:
            anchors = [(0.0, 0.0), (shape_total, coarse_total)]
        else:
            if anchors[0][0] > 0.0:
                anchors.insert(0, (0.0, 0.0))
            if anchors[-1][0] < shape_total:
                anchors.append((shape_total, coarse_total))

        for span in spans:
            c0 = _interp_monotonic(anchors, span.s_start)
            c1 = _interp_monotonic(anchors, span.s_end)
            if c1 < c0:
                c0, c1 = c1, c0
            t_fine_walk = _unit_tangent(span.geom, _MIDPOINT_FACTOR * float(span.geom.length))
            for idx, (cu, cv, ck) in enumerate(cpath):
                seg_lo = coarse_cum[idx]
                seg_hi = coarse_cum[idx + 1]
                ov_lo = max(c0, seg_lo)
                ov_hi = min(c1, seg_hi)
                ov = ov_hi - ov_lo
                if ov <= _MIN_OVERLAP_M:
                    continue
                local_mid = _MIDPOINT_FACTOR * (ov_lo + ov_hi) - seg_lo
                t_coarse_walk = _unit_tangent(coarse_geoms[idx], local_mid)
                walk_sign = 1 if float(np.dot(t_fine_walk, t_coarse_walk)) >= 0.0 else -1
                coarse_c = canonical_edge(cu, cv, ck)
                ori = span.dir_sign * directed_orientation(cu, cv) * walk_sign
                key = (span.fine_edge, coarse_c, ori)
                if ov > agg.get(key, 0.0):
                    agg[key] = ov

    grouped: dict[CanonicalEdge, list[ProvenanceTarget]] = {}
    for (fine_c, coarse_c, ori), ov in agg.items():
        grouped.setdefault(fine_c, []).append(
            ProvenanceTarget(coarse_edge=coarse_c, orientation=ori, overlap_m=ov)
        )
    return ProvenanceMap(grouped)


def _derive_coarse_band(
    band_name: str,
    G_fine: nx.MultiDiGraph,
    paths_fine: Mapping[str, list[tuple[int, int, int]]],
    band_shape_ids: Sequence[str],
    roundabouts: Sequence[LineString],
    topo_m: ResolvedTopologyConfig,
    band_pixel_size: float,
    schedule,
) -> tuple[nx.MultiDiGraph, dict[str, list[tuple[int, int, int]]], ProvenanceMap]:
    band_fine_paths = {sid: paths_fine[sid] for sid in band_shape_ids if paths_fine.get(sid)}
    if not band_fine_paths:
        return nx.MultiDiGraph(), {}, ProvenanceMap({})

    used_fine_edges: dict[CanonicalEdge, LineString] = {}
    terminal_xys: set[tuple[float, float]] = set()
    fine_polylines: dict[str, LineString] = {}
    shape_spans: dict[str, list[_FineEdgeSpan]] = {}

    for sid, fpath in band_fine_paths.items():
        start_n = fpath[0][0]
        end_n = fpath[-1][1]
        terminal_xys.add((float(G_fine.nodes[start_n]["x"]), float(G_fine.nodes[start_n]["y"])))
        terminal_xys.add((float(G_fine.nodes[end_n]["x"]), float(G_fine.nodes[end_n]["y"])))
        for u, v, k in fpath:
            ce = canonical_edge(u, v, k)
            if ce not in used_fine_edges:
                g = _oriented_edge_geom(G_fine, u, v, k)
                if directed_orientation(u, v) == -1:
                    g = LineString(list(reversed(g.coords)))
                used_fine_edges[ce] = g
        poly, spans = _build_fine_polyline_and_spans(G_fine, fpath)
        if poly is not None:
            fine_polylines[sid] = poly
            shape_spans[sid] = spans

    if not used_fine_edges or not fine_polylines:
        return nx.MultiDiGraph(), {}, ProvenanceMap({})

    topo_input = [used_fine_edges[ce] for ce in sorted(used_fine_edges)] + list(roundabouts)
    terminals = [Point(xy) for xy in sorted(terminal_xys)]
    G_coarse_raw = nt.getNetworkTopology(
        topo_input,
        thickness=topo_m.thickness,
        minInnerPerimeter=topo_m.min_inner_perimeter,
        splitAtTeriminals=terminals,
        turnThreshold=topo_m.turn_threshold,
        mergeGap=topo_m.merge_gap,
    )
    detailed = nt.match_routes_detailed(
        fine_polylines,
        G_coarse_raw,
        increment=topo_m.increment,
        scope=topo_m.scope,
    )
    raw_provenance = _project_provenance(G_coarse_raw, detailed, shape_spans)
    raw_paths = {sid: mr.path for sid, mr in detailed.items()}
    G_b, paths_b, lineage = normalize_topology(
        G_coarse_raw,
        raw_paths,
        schedule,
        raw_linestrings=fine_polylines,
        clean_linestrings=fine_polylines,
        roundabouts=roundabouts,
        pixel_size=band_pixel_size,
        track_lineage=True,
    )
    provenance_b = raw_provenance.compose(lineage)
    return G_b, paths_b, provenance_b


def _filter_shapes_for_routes(
    linestrings: Mapping[str, LineString],
    shape_to_routes: Mapping[str, set[str]],
    allowed_routes: Collection[str],
) -> dict[str, LineString]:
    allowed = set(allowed_routes)
    return {
        sid: ls
        for sid, ls in linestrings.items()
        if shape_to_routes.get(sid, set()) & allowed
    }


def build_fine_topology(
    cfg: JarrettConfig,
    *,
    union_routes: Collection[str],
    schedule,
    clean_linestrings: Mapping[str, LineString],
    raw_linestrings: Mapping[str, LineString] | None = None,
    roundabouts: Sequence[LineString] = (),
    latitude: float,
    cache_dir: str | os.PathLike[str] | None = None,
    recompute_all: bool = False,
) -> tuple[BandTopology, str, BandConfig]:
    """Build or load ``G_fine`` over *union_routes* at the finest band's Reference Zoom.

    Bands with ``topology_from`` reuse the referenced owning band's graph and
    provenance (filtering ``paths`` to their own route set) rather than building
    a separate Road Topology or shifting ``G_fine``'s Reference Zoom.

    Returns ``(fine_topology, fine_hash, finest_band)`` so callers can run
    classification on ``G_fine`` before deriving coarser Zoom Band topologies.
    """
    raw_map = clean_linestrings if raw_linestrings is None else raw_linestrings
    shape_to_routes = _build_shape_to_routes(schedule)

    owning_bands = [b for b in cfg.bands if b.topology_from is None]
    finest_band = max(owning_bands, key=lambda b: (b.reference_zoom, b.min_zoom, b.max_zoom))
    route_union = frozenset(str(r) for r in union_routes)

    union_clean = _filter_shapes_for_routes(clean_linestrings, shape_to_routes, route_union)
    union_raw = _filter_shapes_for_routes(raw_map, shape_to_routes, route_union)

    finest_resolved = cfg.resolve_band(finest_band)
    fine_px = pixel_size_for_zoom(latitude, finest_band.reference_zoom)
    fine_topo_m = finest_resolved.topology.resolve_metres(fine_px)
    fine_hash = compute_fine_hash(union_clean, union_raw, roundabouts, fine_topo_m, route_union)

    cache = TopologyCache(cache_dir if cache_dir is not None else cfg.cache.topology_dir)
    t_fine = time.perf_counter()
    cached_fine = None if recompute_all else cache.load_fine(fine_hash)
    if cached_fine is not None:
        G_fine, paths_fine = cached_fine
        logger.debug("Fine topology cache key: %s", fine_hash)
        logger.info(
            "  Fine topology (%s): loaded from cache, %d edges (%s)",
            finest_band.name,
            G_fine.number_of_edges(),
            format_duration(time.perf_counter() - t_fine),
        )
    elif not union_clean:
        G_fine, paths_fine = nx.MultiDiGraph(), {}
        cache.save_fine(fine_hash, G_fine, paths_fine)
        logger.info(
            "  Fine topology (%s): no active shapes (%s)",
            finest_band.name,
            format_duration(time.perf_counter() - t_fine),
        )
    else:
        logger.info(
            "  Fine topology (%s): computing from %d shapes...",
            finest_band.name,
            len(union_clean),
        )
        terminals = [
            Point(xy)
            for xy in sorted(
                {
                    (float(coord[0]), float(coord[1]))
                    for ls in union_clean.values()
                    for coord in (ls.coords[0], ls.coords[-1])
                }
            )
        ]
        topo_input = [union_clean[sid] for sid in sorted(union_clean)] + list(roundabouts)
        t_step = time.perf_counter()
        G_fine_raw = nt.getNetworkTopology(
            topo_input,
            thickness=fine_topo_m.thickness,
            minInnerPerimeter=fine_topo_m.min_inner_perimeter,
            splitAtTeriminals=terminals,
            turnThreshold=fine_topo_m.turn_threshold,
            mergeGap=fine_topo_m.merge_gap,
            carriagewayGap=fine_topo_m.carriageway_gap,
        )
        logger.debug(
            "Computed raw fine network topology (%d edges) (%s)",
            G_fine_raw.number_of_edges(),
            format_duration(time.perf_counter() - t_step),
        )
        t_step = time.perf_counter()
        paths_fine_raw = nt.getMatchedRoutes(
            union_clean,
            G_fine_raw,
            increment=fine_topo_m.increment,
            scope=fine_topo_m.base_scope,
        )
        logger.debug(
            "Matched %d shapes to fine topology (%s)",
            len(paths_fine_raw),
            format_duration(time.perf_counter() - t_step),
        )
        t_step = time.perf_counter()
        G_fine, paths_fine = normalize_topology(
            G_fine_raw,
            paths_fine_raw,
            schedule,
            raw_linestrings=union_raw,
            clean_linestrings=union_clean,
            roundabouts=roundabouts,
            pixel_size=fine_px,
            track_lineage=False,
        )
        logger.debug(
            "Normalized fine topology (%d edges) (%s)",
            G_fine.number_of_edges(),
            format_duration(time.perf_counter() - t_step),
        )
        cache.save_fine(fine_hash, G_fine, paths_fine)
        logger.info(
            "  Fine topology (%s): built %d edges (%s)",
            finest_band.name,
            G_fine.number_of_edges(),
            format_duration(time.perf_counter() - t_fine),
        )

    fine_topology = BandTopology(
        band_name=finest_band.name,
        graph=G_fine,
        paths=paths_fine,
        provenance=None,
    )
    return fine_topology, fine_hash, finest_band


def build_coarse_band_topologies(
    cfg: JarrettConfig,
    *,
    fine_topology: BandTopology,
    fine_hash: str,
    finest_band: BandConfig,
    route_groups,
    schedule,
    clean_linestrings: Mapping[str, LineString],
    roundabouts: Sequence[LineString] = (),
    latitude: float,
    cache_dir: str | os.PathLike[str] | None = None,
    target_bands: Collection[str] | None = None,
    recompute_all: bool = False,
    recompute_bands: bool = False,
) -> dict[str, BandTopology]:
    """Derive or load per-band Road Topologies from a pre-built *fine_topology*."""
    shape_to_routes = _build_shape_to_routes(schedule)
    G_fine = fine_topology.graph
    paths_fine = fine_topology.paths
    cache = TopologyCache(cache_dir if cache_dir is not None else cfg.cache.topology_dir)

    band_route_sets = {b.name: route_groups.members(b.routes) for b in cfg.bands}
    selected = (
        [b for b in cfg.bands if b.name in set(target_bands)]
        if target_bands is not None
        else list(cfg.bands)
    )
    owning_bands = [b for b in cfg.bands if b.topology_from is None]
    owner_effective_routes: dict[str, frozenset[str]] = {}
    for owner in owning_bands:
        eff = set(band_route_sets[owner.name])
        for child in cfg.bands:
            if child.topology_from == owner.name:
                eff.update(band_route_sets[child.name])
        owner_effective_routes[owner.name] = frozenset(eff)

    needed_owners = {
        b.topology_from if b.topology_from is not None else b.name for b in selected
    }
    owner_topologies: dict[
        str,
        tuple[nx.MultiDiGraph, dict[str, list[tuple[int, int, int]]], ProvenanceMap | None],
    ] = {}
    for owner in owning_bands:
        if owner.name not in needed_owners:
            continue
        if owner.name == finest_band.name:
            owner_topologies[owner.name] = (G_fine, paths_fine, None)
            continue

        o_routes = owner_effective_routes[owner.name]
        o_shape_ids = [
            sid
            for sid in sorted(clean_linestrings)
            if shape_to_routes.get(sid, set()) & o_routes
        ]
        o_resolved = cfg.resolve_band(owner)
        o_px = pixel_size_for_zoom(latitude, owner.reference_zoom)
        o_topo_m = o_resolved.topology.resolve_metres(o_px)
        o_hash = compute_band_hash(fine_hash, o_topo_m, o_routes, band_pixel_size=o_px)
        with band_log_context(owner.name):
            t_band = time.perf_counter()
            cached_band = (
                None if (recompute_all or recompute_bands) else cache.load_band(owner.name, o_hash)
            )
            if cached_band is not None:
                G_b, paths_b, prov_b = cached_band
                logger.debug("Coarse topology cache key: %s", o_hash)
                logger.info(
                    "Loaded coarse topology from cache, %d edges (%s)",
                    G_b.number_of_edges(),
                    format_duration(time.perf_counter() - t_band),
                )
            else:
                logger.info(
                    "Deriving coarse topology from '%s' (%d shapes)...",
                    finest_band.name,
                    len(o_shape_ids),
                )
                G_b, paths_b, prov_b = _derive_coarse_band(
                    owner.name,
                    G_fine,
                    paths_fine,
                    o_shape_ids,
                    roundabouts,
                    o_topo_m,
                    o_px,
                    schedule,
                )
                cache.save_band(owner.name, o_hash, G_b, paths_b, prov_b)
                logger.info(
                    "Derived coarse topology, %d edges (%s)",
                    G_b.number_of_edges(),
                    format_duration(time.perf_counter() - t_band),
                )
        owner_topologies[owner.name] = (G_b, paths_b, prov_b)

    band_topologies: dict[str, BandTopology] = {}
    for band in selected:
        source_name = band.topology_from if band.topology_from is not None else band.name
        src_graph, src_paths, src_prov = owner_topologies[source_name]
        b_routes = band_route_sets[band.name]
        b_shape_ids = [
            sid
            for sid in sorted(clean_linestrings)
            if shape_to_routes.get(sid, set()) & b_routes
        ]
        filtered_paths = {sid: src_paths[sid] for sid in b_shape_ids if sid in src_paths}
        band_topologies[band.name] = BandTopology(
            band_name=band.name,
            graph=src_graph,
            paths=filtered_paths,
            provenance=src_prov,
        )

    return band_topologies


def build_multiscale_topologies(
    cfg: JarrettConfig,
    *,
    route_groups,
    schedule,
    clean_linestrings: Mapping[str, LineString],
    raw_linestrings: Mapping[str, LineString] | None = None,
    roundabouts: Sequence[LineString] = (),
    latitude: float,
    cache_dir: str | os.PathLike[str] | None = None,
    target_bands: Collection[str] | None = None,
    recompute_all: bool = False,
    recompute_bands: bool = False,
) -> tuple[BandTopology, dict[str, BandTopology]]:
    """Build or load ``G_fine`` (over all bands' route union) and derived coarser band topologies.

    Returns ``(fine_topology, band_topologies)`` where ``fine_topology`` holds the
    normalized union base graph/paths (``provenance=None``) and ``band_topologies``
    maps each requested band name to its :class:`BandTopology`.
    """
    union_routes: frozenset[str] = frozenset().union(
        *(route_groups.members(b.routes) for b in cfg.bands)
    )
    fine_topology, fine_hash, finest_band = build_fine_topology(
        cfg,
        union_routes=union_routes,
        schedule=schedule,
        clean_linestrings=clean_linestrings,
        raw_linestrings=raw_linestrings,
        roundabouts=roundabouts,
        latitude=latitude,
        cache_dir=cache_dir,
        recompute_all=recompute_all,
    )
    band_topologies = build_coarse_band_topologies(
        cfg,
        fine_topology=fine_topology,
        fine_hash=fine_hash,
        finest_band=finest_band,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean_linestrings,
        roundabouts=roundabouts,
        latitude=latitude,
        cache_dir=cache_dir,
        target_bands=target_bands,
        recompute_all=recompute_all,
        recompute_bands=recompute_bands,
    )
    return fine_topology, band_topologies
