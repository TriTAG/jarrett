"""Declarative Route Groups: validation, topological evaluation, and nesting checks."""

from __future__ import annotations

import numbers
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

ALL_ROUTES_GROUP = "all"
SELECTOR_KEYS: tuple[str, ...] = (
    "routes",
    "route_types",
    "agencies",
    "any_of",
    "all_of",
    "none_of",
)
_DFS_UNVISITED = 0
_DFS_VISITING = 1
_DFS_VISITED = 2
_NUMERIC_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")


def _config_error(message: str) -> ValueError:
    from .config import ConfigError

    return ConfigError(message)


def validate_route_pattern(pattern: str, context: str) -> None:
    """Validate that a numeric range pattern ``'lo-hi'`` has ``lo <= hi``."""
    match = _NUMERIC_RANGE_RE.match(pattern)
    if match and int(match.group(1)) > int(match.group(2)):
        raise _config_error(f"Invalid numeric range {pattern!r} in {context}")


def match_route_pattern(identifier: str, pattern: str) -> bool:
    """Return True if *identifier* equals *pattern* or falls inside its inclusive numeric range."""
    ident = str(identifier)
    if ident == pattern:
        return True
    match = _NUMERIC_RANGE_RE.match(pattern)
    if match and ident.isdigit():
        lo, hi = int(match.group(1)), int(match.group(2))
        val = int(ident)
        return lo <= val <= hi
    return False


@dataclass(frozen=True)
class RouteGroupConfig:
    """Declarative definition of a named Route Group.

    Exactly one selector field must be non-empty: ``routes``, ``route_types``,
    ``agencies``, ``any_of``, ``all_of``, or ``none_of``.
    """

    routes: tuple[str, ...] = ()
    route_types: tuple[int, ...] = ()
    agencies: tuple[str, ...] = ()
    any_of: tuple[str, ...] = ()
    all_of: tuple[str, ...] = ()
    none_of: tuple[str, ...] = ()


def _active_selectors(group: RouteGroupConfig) -> tuple[str, ...]:
    return tuple(key for key in SELECTOR_KEYS if getattr(group, key))


def _group_refs(group: RouteGroupConfig) -> tuple[str, ...]:
    return (*group.any_of, *group.all_of, *group.none_of)


def validate_route_groups(groups: Mapping[str, RouteGroupConfig]) -> tuple[str, ...]:
    """Validate *groups* and return a deterministic topological evaluation order.

    Raises ``ConfigError`` when redefining the reserved ``"all"`` group, specifying
    zero or multiple selector keys, referencing unknown Route Groups, supplying
    inverted numeric ranges, or introducing cycles through ``any_of``, ``all_of``,
    or ``none_of``.
    """
    selector_list = ", ".join(repr(k) for k in SELECTOR_KEYS)
    for name, group in groups.items():
        if not name or not name.strip():
            raise _config_error("Route Group name must be a non-empty string")
        if name == ALL_ROUTES_GROUP:
            raise _config_error(
                f"Cannot redefine reserved built-in Route Group {ALL_ROUTES_GROUP!r}"
            )
        active = _active_selectors(group)
        if not active:
            raise _config_error(
                f"Route Group {name!r} must specify one non-empty selector ({selector_list})"
            )
        if len(active) > 1:
            got = ", ".join(repr(k) for k in active)
            raise _config_error(
                f"Route Group {name!r} may specify only one selector key, got {got}; "
                "combine groups using 'any_of', 'all_of', or 'none_of'"
            )
        for pat in group.routes:
            validate_route_pattern(pat, f"route_groups.{name}.routes")

        for ref in _group_refs(group):
            if ref != ALL_ROUTES_GROUP and ref not in groups:
                raise _config_error(
                    f"Unknown Route Group {ref!r} referenced by route_groups.{name}"
                )

    # Depth-first topological sort with explicit cycle detection across combinators.
    visiting: dict[str, int] = {}
    stack: list[str] = []
    order: list[str] = []

    def _visit(name: str) -> None:
        state = visiting.get(name, _DFS_UNVISITED)
        if state == _DFS_VISITED:
            return
        if state == _DFS_VISITING:
            start = stack.index(name)
            cycle = " -> ".join((*stack[start:], name))
            raise _config_error(f"Route Group dependency cycle detected: {cycle}")
        visiting[name] = _DFS_VISITING
        stack.append(name)
        deps = sorted({ref for ref in _group_refs(groups[name]) if ref != ALL_ROUTES_GROUP})
        for dep in deps:
            _visit(dep)
        stack.pop()
        visiting[name] = _DFS_VISITED
        order.append(name)

    for name in sorted(groups.keys()):
        _visit(name)
    return tuple(order)


def _route_identifiers(route_id: str, info: Mapping[str, object]) -> tuple[str, ...]:
    idents: list[str] = []
    short_name = info.get("route_short_name")
    if short_name is not None:
        idents.append(str(short_name))
    if route_id not in idents:
        idents.append(route_id)
    return tuple(idents)


def _route_type_int(info: Mapping[str, object]) -> int | None:
    route_type = info.get("route_type")
    if isinstance(route_type, bool) or not isinstance(route_type, numbers.Integral):
        return None
    return int(route_type)


def _route_agencies(info: Mapping[str, object]) -> tuple[str, ...]:
    values: list[str] = []
    for key in ("agency_id", "agency_name"):
        raw = info.get(key)
        if raw is not None:
            text = str(raw)
            if text and text not in values:
                values.append(text)
    return tuple(values)


class ResolvedRouteGroups:
    """Evaluated Route Group memberships against a specific GTFS route metadata table."""

    def __init__(self, resolved: Mapping[str, frozenset[str]]) -> None:
        self._resolved: dict[str, frozenset[str]] = dict(resolved)

    @classmethod
    def from_metadata(
        cls,
        groups: Mapping[str, RouteGroupConfig],
        route_metadata: Mapping[str, Mapping[str, object]],
    ) -> ResolvedRouteGroups:
        """Validate *groups* and evaluate every group's membership over *route_metadata*."""
        order = validate_route_groups(groups)
        route_index: dict[str, tuple[tuple[str, ...], int | None, tuple[str, ...]]] = {
            str(rid): (
                _route_identifiers(str(rid), info),
                _route_type_int(info),
                _route_agencies(info),
            )
            for rid, info in route_metadata.items()
        }
        all_routes = frozenset(route_index.keys())
        resolved: dict[str, frozenset[str]] = {ALL_ROUTES_GROUP: all_routes}
        for name in order:
            group = groups[name]
            if group.routes:
                matched = {
                    route_id
                    for route_id, (idents, _, _) in route_index.items()
                    if any(
                        match_route_pattern(ident, pat)
                        for ident in idents
                        for pat in group.routes
                    )
                }
            elif group.route_types:
                type_set = set(group.route_types)
                matched = {
                    route_id
                    for route_id, (_, rtype, _) in route_index.items()
                    if rtype is not None and rtype in type_set
                }
            elif group.agencies:
                agency_set = set(group.agencies)
                matched = {
                    route_id
                    for route_id, (_, _, agencies) in route_index.items()
                    if any(agency in agency_set for agency in agencies)
                }
            elif group.any_of:
                matched = set().union(*(resolved[ref] for ref in group.any_of))
            elif group.all_of:
                matched = set.intersection(*(set(resolved[ref]) for ref in group.all_of))
            else:
                excluded = set().union(*(resolved[ref] for ref in group.none_of))
                matched = set(all_routes - excluded)
            resolved[name] = frozenset(matched)
        return cls(resolved)

    def _require(self, group_name: str) -> frozenset[str]:
        if group_name not in self._resolved:
            raise _config_error(f"Unknown Route Group {group_name!r}")
        return self._resolved[group_name]

    def members(self, group_names: Collection[str]) -> frozenset[str]:
        """Return the union of GTFS ``route_id`` members across *group_names*."""
        if isinstance(group_names, str):
            raise TypeError("group_names must be a collection of group names, not a bare str")
        union: set[str] = set()
        for name in group_names:
            union.update(self._require(name))
        return frozenset(union)

    def contains(self, group_name: str, route_id: str) -> bool:
        """Return True if *route_id* belongs to *group_name*."""
        return str(route_id) in self._require(group_name)

    def check_nesting_warnings(self, bands: Sequence[object]) -> list[str]:
        """Warn whenever a coarser Zoom Band includes routes omitted by the next finer band."""
        if len(bands) < 2:
            return []
        ordered = sorted(bands, key=lambda b: b.min_zoom)
        warnings: list[str] = []
        for coarser, finer in zip(ordered[:-1], ordered[1:]):
            dropped = sorted(self.members(coarser.routes) - self.members(finer.routes))
            if dropped:
                joined = ", ".join(dropped)
                warnings.append(
                    f"Non-nested Zoom Band route sets: band {coarser.name!r} "
                    f"(min_zoom={coarser.min_zoom}) includes route(s) [{joined}] "
                    f"omitted by finer band {finer.name!r} (min_zoom={finer.min_zoom})."
                )
        return warnings
