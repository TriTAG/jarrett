"""Declarative Route Groups: validation, topological evaluation, and nesting checks."""

from __future__ import annotations

import numbers
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

ALL_ROUTES_GROUP = "all"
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

    Evaluated as the union of all positive selectors (``routes``, ``route_types``,
    ``include``) minus the union of all negative selectors (``exclude``,
    ``exclude_routes``, ``exclude_route_types``). ``service_levels`` and
    ``exclude_service_levels`` are reserved slots for Milestone 2 frequency tiers.
    """

    routes: tuple[str, ...] = ()
    route_types: tuple[int, ...] = ()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    exclude_routes: tuple[str, ...] = ()
    exclude_route_types: tuple[int, ...] = ()
    service_levels: tuple[str, ...] = ()
    exclude_service_levels: tuple[str, ...] = ()


def validate_route_groups(groups: Mapping[str, RouteGroupConfig]) -> tuple[str, ...]:
    """Validate *groups* and return a deterministic topological evaluation order.

    Raises ``ConfigError`` when redefining the reserved ``"all"`` group, omitting
    positive selectors, referencing unknown Route Groups, supplying inverted numeric
    ranges, or introducing cycles through ``include`` or ``exclude``.
    """
    for name, group in groups.items():
        if not name or not name.strip():
            raise _config_error("Route Group name must be a non-empty string")
        if name == ALL_ROUTES_GROUP:
            raise _config_error(
                f"Cannot redefine reserved built-in Route Group {ALL_ROUTES_GROUP!r}"
            )
        if not (group.routes or group.route_types or group.include):
            raise _config_error(
                f"Route Group {name!r} must specify at least one positive selector "
                "('routes', 'route_types', or 'include'; use include = [\"all\"] for complement groups)"
            )
        for pat in group.routes:
            validate_route_pattern(pat, f"route_groups.{name}.routes")
        for pat in group.exclude_routes:
            validate_route_pattern(pat, f"route_groups.{name}.exclude_routes")

        for ref in (*group.include, *group.exclude):
            if ref != ALL_ROUTES_GROUP and ref not in groups:
                raise _config_error(
                    f"Unknown Route Group {ref!r} referenced by route_groups.{name}"
                )

    # Depth-first topological sort with explicit cycle detection across include & exclude.
    visiting: dict[str, int] = {}
    stack: list[str] = []
    order: list[str] = []

    def _visit(name: str) -> None:
        state = visiting.get(name, 0)
        if state == 2:
            return
        if state == 1:
            start = stack.index(name)
            cycle = " -> ".join((*stack[start:], name))
            raise _config_error(f"Route Group dependency cycle detected: {cycle}")
        visiting[name] = 1
        stack.append(name)
        group = groups[name]
        deps = sorted(
            {
                ref
                for ref in (*group.include, *group.exclude)
                if ref != ALL_ROUTES_GROUP
            }
        )
        for dep in deps:
            _visit(dep)
        stack.pop()
        visiting[name] = 2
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


def _match_routes(
    route_index: Mapping[str, tuple[tuple[str, ...], int | None]],
    patterns: Sequence[str],
    route_types: Sequence[int],
) -> set[str]:
    if not patterns and not route_types:
        return set()
    type_set = set(route_types)
    matched: set[str] = set()
    for route_id, (idents, rtype) in route_index.items():
        if patterns and any(
            match_route_pattern(ident, pat)
            for ident in idents
            for pat in patterns
        ):
            matched.add(route_id)
            continue
        if type_set and rtype is not None and rtype in type_set:
            matched.add(route_id)
    return matched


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
        route_index: dict[str, tuple[tuple[str, ...], int | None]] = {
            str(rid): (_route_identifiers(str(rid), info), _route_type_int(info))
            for rid, info in route_metadata.items()
        }
        resolved: dict[str, frozenset[str]] = {
            ALL_ROUTES_GROUP: frozenset(route_index.keys())
        }
        for name in order:
            group = groups[name]
            positive = _match_routes(route_index, group.routes, group.route_types)
            for ref in group.include:
                positive.update(resolved[ref])
            negative = _match_routes(
                route_index, group.exclude_routes, group.exclude_route_types
            )
            for ref in group.exclude:
                negative.update(resolved[ref])
            resolved[name] = frozenset(positive - negative)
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
