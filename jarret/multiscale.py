"""Hybrid multi-scale Road Topology, signed edge provenance, and content-addressed cache."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import network_topology as nt
import networkx as nx
from shapely.geometry import LineString

from .config import ResolvedTopologyConfig
from .topology import CanonicalEdge, EdgeLineage

TOPOLOGY_CACHE_VERSION = 1
_BAND_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_HASH_LEN = 16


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
    return [[round(float(x), 6), round(float(y), 6)] for x, y in ls.coords]


def _canonical_topo_params(topo_m: ResolvedTopologyConfig) -> dict[str, float]:
    return {
        "thickness": round(float(topo_m.thickness), 6),
        "min_inner_perimeter": round(float(topo_m.min_inner_perimeter), 6),
        "turn_threshold": round(float(topo_m.turn_threshold), 6),
        "scope": round(float(topo_m.scope), 6),
        "merge_gap": round(float(topo_m.merge_gap), 6),
        "increment": round(float(topo_m.increment), 6),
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
    cache_version: int = TOPOLOGY_CACHE_VERSION,
    nt_version: str | None = None,
) -> str:
    """Compute the content-addressed hash for ``band_<name>_<hash>.pickle``."""
    payload = {
        "cache_version": int(cache_version),
        "nt_version": nt.__version__ if nt_version is None else str(nt_version),
        "fine_hash": str(fine_hash),
        "topology": _canonical_topo_params(topo_m),
        "routes": sorted(str(r) for r in band_routes),
    }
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
        """Load cached ``(G_fine, paths_fine)``, or ``None`` on cache miss."""
        path = self.fine_path(fine_hash)
        if not path.exists():
            return None
        with open(path, "rb") as fp:
            G, paths = pickle.load(fp)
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
        """Load cached ``(G_b, paths_b, provenance_b)``, or ``None`` on cache miss."""
        path = self.band_path(band_name, band_hash)
        if not path.exists():
            return None
        with open(path, "rb") as fp:
            G, paths, provenance = pickle.load(fp)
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
