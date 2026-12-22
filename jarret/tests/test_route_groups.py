"""Unit tests for declarative Route Groups and Zoom Band nesting checks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ..config import ConfigError
from ..route_groups import (
    ResolvedRouteGroups,
    RouteGroupConfig,
    validate_route_groups,
)

_SAMPLE_METADATA = {
    "rid_ion_lrt": {"route_id": "rid_ion_lrt", "route_short_name": "301", "route_type": 0},
    "rid_ion_bus": {"route_id": "rid_ion_bus", "route_short_name": "302", "route_type": 3},
    "7": {"route_id": "7", "route_short_name": "7", "route_type": 3},
    "201": {"route_id": "201", "route_short_name": "201", "route_type": 3},
    "204": {"route_id": "204", "route_short_name": "204", "route_type": 3},
    "6": {"route_id": "6", "route_short_name": "6", "route_type": 3},
    "GO_LW": {"route_id": "GO_LW", "route_short_name": "LW", "route_type": 2},
}


def test_route_groups_resolve_selectors_ranges_and_composition():
    groups = {
        "ion": RouteGroupConfig(routes=("301", "302")),
        "rail": RouteGroupConfig(route_types=(0, 2)),
        "rapid": RouteGroupConfig(include=("ion",), routes=("7", "200-299")),
        "local": RouteGroupConfig(
            include=("all",),
            exclude=("rapid",),
            exclude_route_types=(2,),
        ),
        "rapid_no_ion_bus": RouteGroupConfig(include=("rapid",), exclude_routes=("302",)),
    }

    order = validate_route_groups(groups)
    assert order.index("ion") < order.index("rapid")
    assert order.index("rapid") < order.index("local")
    assert order.index("rapid") < order.index("rapid_no_ion_bus")

    resolved = ResolvedRouteGroups.from_metadata(groups, _SAMPLE_METADATA)
    assert resolved.members(("all",)) == frozenset(_SAMPLE_METADATA.keys())
    assert resolved.members(("ion",)) == frozenset({"rid_ion_lrt", "rid_ion_bus"})
    assert resolved.members(("rail",)) == frozenset({"rid_ion_lrt", "GO_LW"})
    assert resolved.members(("rapid",)) == frozenset({"rid_ion_lrt", "rid_ion_bus", "7", "201", "204"})
    assert resolved.members(("local",)) == frozenset({"6"})
    assert resolved.members(("rapid_no_ion_bus",)) == frozenset({"rid_ion_lrt", "7", "201", "204"})
    assert resolved.members(("ion", "rail")) == frozenset({"rid_ion_lrt", "rid_ion_bus", "GO_LW"})

    assert resolved.contains("ion", "rid_ion_lrt")
    assert not resolved.contains("ion", "6")
    assert resolved.contains("all", "6")


def test_route_groups_reject_redefining_all_missing_positive_unknown_and_cycles():
    with pytest.raises(ConfigError, match="reserved"):
        validate_route_groups({"all": RouteGroupConfig(routes=("7",))})

    with pytest.raises(ConfigError, match="positive selector"):
        validate_route_groups({"empty": RouteGroupConfig(exclude_routes=("7",))})

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        validate_route_groups({"bad": RouteGroupConfig(include=("missing",))})

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        validate_route_groups({"bad": RouteGroupConfig(include=("all",), exclude=("missing",))})

    with pytest.raises(ConfigError, match="cycle"):
        validate_route_groups({"self": RouteGroupConfig(include=("self",))})

    with pytest.raises(ConfigError, match="cycle"):
        validate_route_groups(
            {
                "a": RouteGroupConfig(include=("b",)),
                "b": RouteGroupConfig(include=("all",), exclude=("a",)),
            }
        )

    with pytest.raises(ConfigError, match="Invalid numeric range"):
        validate_route_groups({"bad_range": RouteGroupConfig(routes=("299-200",))})

    with pytest.raises(ConfigError, match="Invalid numeric range"):
        validate_route_groups(
            {"bad_excl_range": RouteGroupConfig(include=("all",), exclude_routes=("99-10",))}
        )

    resolved = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))}, _SAMPLE_METADATA
    )
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        resolved.members(("nope",))
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        resolved.contains("nope", "7")


def test_check_nesting_warnings_flags_routes_dropped_in_finer_bands():
    groups = {
        "ion": RouteGroupConfig(routes=("301", "302")),
        "rail": RouteGroupConfig(route_types=(2,)),
    }
    resolved = ResolvedRouteGroups.from_metadata(groups, _SAMPLE_METADATA)

    nested_bands = [
        SimpleNamespace(name="regional", min_zoom=9, max_zoom=11, reference_zoom=10, routes=("ion",)),
        SimpleNamespace(name="urban", min_zoom=11, max_zoom=15, reference_zoom=12, routes=("all",)),
    ]
    assert resolved.check_nesting_warnings(nested_bands) == []

    non_nested_bands = [
        SimpleNamespace(name="regional", min_zoom=9, max_zoom=11, reference_zoom=10, routes=("ion", "rail")),
        SimpleNamespace(name="urban", min_zoom=11, max_zoom=15, reference_zoom=12, routes=("ion",)),
    ]
    warnings = resolved.check_nesting_warnings(non_nested_bands)
    assert len(warnings) == 1
    assert "regional" in warnings[0]
    assert "urban" in warnings[0]
    assert "GO_LW" in warnings[0]


def test_route_groups_accept_numpy_integral_route_types():
    metadata = {
        "bus_np": {"route_id": "bus_np", "route_short_name": "10", "route_type": np.int64(3)},
        "rail_np": {"route_id": "rail_np", "route_short_name": "R1", "route_type": np.int64(2)},
        "bool_bad": {"route_id": "bool_bad", "route_short_name": "X", "route_type": True},
    }
    groups = {
        "buses": RouteGroupConfig(route_types=(3,)),
        "non_bus": RouteGroupConfig(include=("all",), exclude_route_types=(3,)),
    }
    resolved = ResolvedRouteGroups.from_metadata(groups, metadata)
    assert resolved.members(("buses",)) == frozenset({"bus_np"})
    assert resolved.members(("non_bus",)) == frozenset({"rail_np", "bool_bad"})
