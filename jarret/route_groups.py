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
    "service_levels",
    "stopping_patterns",
    "any_of",
    "all_of",
    "none_of",
)
# Selector keys whose membership depends on schedule-based classification rather
# than static GTFS metadata.
CLASSIFICATION_SELECTOR_KEYS: tuple[str, ...] = (
    "service_levels",
    "stopping_patterns",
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


def unmatched_route_patterns(
    patterns: Sequence[str], route_metadata: Mapping[str, Mapping[str, object]]
) -> tuple[str, ...]:
    """Return the *patterns* that match no route in *route_metadata*, in the given order."""
    identifiers = {
        ident
        for rid, info in route_metadata.items()
        for ident in route_identifiers(str(rid), info)
    }
    return tuple(
        pattern
        for pattern in patterns
        if not any(match_route_pattern(ident, pattern) for ident in identifiers)
    )


@dataclass(frozen=True)
class RouteGroupConfig:
    """Declarative definition of a named Route Group.

    Exactly one selector field must be non-empty: ``routes``, ``route_types``,
    ``agencies``, ``service_levels``, ``stopping_patterns``, ``any_of``,
    ``all_of``, or ``none_of``.
    """

    routes: tuple[str, ...] = ()
    route_types: tuple[int, ...] = ()
    agencies: tuple[str, ...] = ()
    service_levels: tuple[str, ...] = ()
    stopping_patterns: tuple[str, ...] = ()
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


def group_classification_dependencies(
    groups: Mapping[str, RouteGroupConfig],
    group_names: Collection[str],
) -> frozenset[str]:
    """Return classification selector keys that any named group depends on.

    Checks direct selectors and transitive references through ``any_of``,
    ``all_of``, and ``none_of``.
    """
    if isinstance(group_names, str):
        raise TypeError("group_names must be a collection of group names, not a bare str")
    order = validate_route_groups(groups)
    deps_by_group: dict[str, frozenset[str]] = {ALL_ROUTES_GROUP: frozenset()}
    for name in order:
        group = groups[name]
        direct = {key for key in CLASSIFICATION_SELECTOR_KEYS if getattr(group, key)}
        transitive = set().union(*(deps_by_group[ref] for ref in _group_refs(group)))
        deps_by_group[name] = frozenset(direct | transitive)
    result: set[str] = set()
    for name in group_names:
        if name not in deps_by_group:
            raise _config_error(f"Unknown Route Group {name!r}")
        result.update(deps_by_group[name])
    return frozenset(result)


def route_identifiers(route_id: str, info: Mapping[str, object]) -> tuple[str, ...]:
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


def _build_route_index(
    route_metadata: Mapping[str, Mapping[str, object]],
) -> dict[str, tuple[tuple[str, ...], int | None, tuple[str, ...]]]:
    return {
        str(rid): (
            route_identifiers(str(rid), info),
            _route_type_int(info),
            _route_agencies(info),
        )
        for rid, info in route_metadata.items()
    }


def _match_static_selector(
    group: RouteGroupConfig,
    route_index: Mapping[str, tuple[tuple[str, ...], int | None, tuple[str, ...]]],
) -> frozenset[str]:
    if group.routes:
        return frozenset(
            route_id
            for route_id, (idents, _, _) in route_index.items()
            if any(
                match_route_pattern(ident, pat)
                for ident in idents
                for pat in group.routes
            )
        )
    if group.route_types:
        type_set = set(group.route_types)
        return frozenset(
            route_id
            for route_id, (_, rtype, _) in route_index.items()
            if rtype is not None and rtype in type_set
        )
    agency_set = set(group.agencies)
    return frozenset(
        route_id
        for route_id, (_, _, agencies) in route_index.items()
        if any(agency in agency_set for agency in agencies)
    )


class PartialRouteGroups:
    """Pre-classification ``(certain, possible)`` membership bounds for Route Groups."""

    def __init__(self, bounds: Mapping[str, tuple[frozenset[str], frozenset[str]]]) -> None:
        self._bounds: dict[str, tuple[frozenset[str], frozenset[str]]] = dict(bounds)

    def _require(self, group_name: str) -> tuple[frozenset[str], frozenset[str]]:
        if group_name not in self._bounds:
            raise _config_error(f"Unknown Route Group {group_name!r}")
        return self._bounds[group_name]

    def certain(self, group_names: Collection[str]) -> frozenset[str]:
        """Return the union of routes guaranteed to belong to *group_names*."""
        if isinstance(group_names, str):
            raise TypeError("group_names must be a collection of group names, not a bare str")
        union: set[str] = set()
        for name in group_names:
            union.update(self._require(name)[0])
        return frozenset(union)

    def possible(self, group_names: Collection[str]) -> frozenset[str]:
        """Return the union of routes that might belong to *group_names* after classification."""
        if isinstance(group_names, str):
            raise TypeError("group_names must be a collection of group names, not a bare str")
        union: set[str] = set()
        for name in group_names:
            union.update(self._require(name)[1])
        return frozenset(union)

    def resolve_static(self, group_names: Collection[str]) -> frozenset[str]:
        """Resolve *group_names* that do not depend on classification.

        Raises ``ConfigError`` if any referenced group has ``certain != possible``.
        """
        if isinstance(group_names, str):
            raise TypeError("group_names must be a collection of group names, not a bare str")
        union: set[str] = set()
        for name in group_names:
            cert, poss = self._require(name)
            if cert != poss:
                raise _config_error(
                    f"Route Group {name!r} depends on classification and cannot be "
                    "resolved statically before classification runs"
                )
            union.update(cert)
        return frozenset(union)


class ResolvedRouteGroups:
    """Evaluated Route Group memberships against a specific GTFS route metadata table."""

    def __init__(self, resolved: Mapping[str, frozenset[str]]) -> None:
        self._resolved: dict[str, frozenset[str]] = dict(resolved)

    @classmethod
    def partial_from_metadata(
        cls,
        groups: Mapping[str, RouteGroupConfig],
        route_metadata: Mapping[str, Mapping[str, object]],
    ) -> PartialRouteGroups:
        """Compute ``(certain, possible)`` bounds for every group before classification."""
        order = validate_route_groups(groups)
        route_index = _build_route_index(route_metadata)
        all_routes = frozenset(route_index.keys())
        bounds: dict[str, tuple[frozenset[str], frozenset[str]]] = {
            ALL_ROUTES_GROUP: (all_routes, all_routes)
        }
        for name in order:
            group = groups[name]
            if group.routes or group.route_types or group.agencies:
                matched = _match_static_selector(group, route_index)
                bounds[name] = (matched, matched)
            elif group.service_levels or group.stopping_patterns:
                bounds[name] = (frozenset(), all_routes)
            elif group.any_of:
                cert = frozenset().union(*(bounds[ref][0] for ref in group.any_of))
                poss = frozenset().union(*(bounds[ref][1] for ref in group.any_of))
                bounds[name] = (cert, poss)
            elif group.all_of:
                cert = frozenset.intersection(*(bounds[ref][0] for ref in group.all_of))
                poss = frozenset.intersection(*(bounds[ref][1] for ref in group.all_of))
                bounds[name] = (cert, poss)
            else:
                excl_poss = frozenset().union(*(bounds[ref][1] for ref in group.none_of))
                excl_cert = frozenset().union(*(bounds[ref][0] for ref in group.none_of))
                bounds[name] = (all_routes - excl_poss, all_routes - excl_cert)
        return PartialRouteGroups(bounds)

    @classmethod
    def from_metadata(
        cls,
        groups: Mapping[str, RouteGroupConfig],
        route_metadata: Mapping[str, Mapping[str, object]],
        *,
        route_service_levels: Mapping[str, str] | None = None,
        route_stopping_patterns: Mapping[str, str] | None = None,
    ) -> ResolvedRouteGroups:
        """Validate *groups* and evaluate every group's membership over *route_metadata*."""
        order = validate_route_groups(groups)
        route_index = _build_route_index(route_metadata)
        all_routes = frozenset(route_index.keys())
        resolved: dict[str, frozenset[str]] = {ALL_ROUTES_GROUP: all_routes}
        for name in order:
            group = groups[name]
            if group.routes or group.route_types or group.agencies:
                resolved[name] = _match_static_selector(group, route_index)
            elif group.service_levels:
                if route_service_levels is None:
                    raise _config_error(
                        f"Route Group {name!r} selects by 'service_levels', which cannot "
                        "be resolved without Service Level classification"
                    )
                level_set = set(group.service_levels)
                resolved[name] = frozenset(
                    rid for rid in all_routes if route_service_levels.get(rid) in level_set
                )
            elif group.stopping_patterns:
                if route_stopping_patterns is None:
                    raise _config_error(
                        f"Route Group {name!r} selects by 'stopping_patterns', which cannot "
                        "be resolved without Stopping Pattern detection"
                    )
                pattern_set = set(group.stopping_patterns)
                resolved[name] = frozenset(
                    rid
                    for rid in all_routes
                    if route_stopping_patterns.get(rid) in pattern_set
                )
            elif group.any_of:
                resolved[name] = frozenset().union(*(resolved[ref] for ref in group.any_of))
            elif group.all_of:
                resolved[name] = frozenset.intersection(
                    *(resolved[ref] for ref in group.all_of)
                )
            else:
                excluded = set().union(*(resolved[ref] for ref in group.none_of))
                resolved[name] = all_routes - excluded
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
