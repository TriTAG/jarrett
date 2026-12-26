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
    "rid_ion_lrt": {
        "route_id": "rid_ion_lrt",
        "route_short_name": "301",
        "route_type": 0,
        "agency_id": "grt",
        "agency_name": "Grand River Transit",
    },
    "rid_ion_bus": {
        "route_id": "rid_ion_bus",
        "route_short_name": "302",
        "route_type": 3,
        "agency_id": "grt",
        "agency_name": "Grand River Transit",
    },
    "7": {
        "route_id": "7",
        "route_short_name": "7",
        "route_type": 3,
        "agency_id": "grt",
        "agency_name": "Grand River Transit",
    },
    "201": {
        "route_id": "201",
        "route_short_name": "201",
        "route_type": 3,
        "agency_id": "grt",
        "agency_name": "Grand River Transit",
    },
    "204": {
        "route_id": "204",
        "route_short_name": "204",
        "route_type": 3,
        "agency_id": "grt",
        "agency_name": "Grand River Transit",
    },
    "6": {
        "route_id": "6",
        "route_short_name": "6",
        "route_type": 3,
        "agency_id": "grt",
        "agency_name": "Grand River Transit",
    },
    "GO_LW": {
        "route_id": "GO_LW",
        "route_short_name": "LW",
        "route_type": 2,
        "agency_id": "go",
        "agency_name": "GO Transit",
    },
    "UP": {
        "route_id": "UP",
        "route_short_name": "UP",
        "route_type": 2,
        "agency_id": None,
        "agency_name": "UP Express",
    },
}


def test_route_groups_resolve_selectors_ranges_agencies_and_combinators():
    groups = {
        "ion": RouteGroupConfig(routes=("301", "302")),
        "ion_bus": RouteGroupConfig(routes=("302",)),
        "rail": RouteGroupConfig(route_types=(0, 2)),
        "buses": RouteGroupConfig(route_types=(3,)),
        "go_by_id": RouteGroupConfig(agencies=("go",)),
        "up_by_name": RouteGroupConfig(agencies=("UP Express",)),
        "rapid_buses": RouteGroupConfig(routes=("7", "200-299")),
        "rapid": RouteGroupConfig(any_of=("ion", "rapid_buses")),
        "not_rapid_or_rail": RouteGroupConfig(none_of=("rapid", "rail")),
        "not_ion_bus": RouteGroupConfig(none_of=("ion_bus",)),
        "rapid_no_ion_bus": RouteGroupConfig(all_of=("rapid", "not_ion_bus")),
        "non_up_rail": RouteGroupConfig(all_of=("rail", "not_up")),
        "not_up": RouteGroupConfig(none_of=("up_by_name",)),
        "nothing": RouteGroupConfig(none_of=("all",)),
        "rapid_and_buses": RouteGroupConfig(all_of=("rapid", "buses")),
    }

    order = validate_route_groups(groups)
    assert order.index("ion") < order.index("rapid")
    assert order.index("rapid_buses") < order.index("rapid")
    assert order.index("rapid") < order.index("not_rapid_or_rail")
    assert order.index("rapid") < order.index("rapid_no_ion_bus")
    assert order.index("not_ion_bus") < order.index("rapid_no_ion_bus")

    resolved = ResolvedRouteGroups.from_metadata(groups, _SAMPLE_METADATA)
    assert resolved.members(("all",)) == frozenset(_SAMPLE_METADATA.keys())
    assert resolved.members(("ion",)) == frozenset({"rid_ion_lrt", "rid_ion_bus"})
    assert resolved.members(("rail",)) == frozenset({"rid_ion_lrt", "GO_LW", "UP"})
    assert resolved.members(("go_by_id",)) == frozenset({"GO_LW"})
    assert resolved.members(("up_by_name",)) == frozenset({"UP"})
    assert resolved.members(("rapid",)) == frozenset({"rid_ion_lrt", "rid_ion_bus", "7", "201", "204"})
    assert resolved.members(("not_rapid_or_rail",)) == frozenset({"6"})
    assert resolved.members(("rapid_no_ion_bus",)) == frozenset({"rid_ion_lrt", "7", "201", "204"})
    assert resolved.members(("non_up_rail",)) == frozenset({"rid_ion_lrt", "GO_LW"})
    assert resolved.members(("nothing",)) == frozenset()
    assert resolved.members(("rapid_and_buses",)) == frozenset({"rid_ion_bus", "7", "201", "204"})
    assert resolved.members(("ion", "go_by_id")) == frozenset({"rid_ion_lrt", "rid_ion_bus", "GO_LW"})

    assert resolved.contains("ion", "rid_ion_lrt")
    assert not resolved.contains("ion", "6")
    assert resolved.contains("all", "6")


def test_route_groups_reject_invalid_definitions_and_cycles():
    with pytest.raises(ConfigError, match="non-empty string"):
        validate_route_groups({"": RouteGroupConfig(routes=("7",))})

    with pytest.raises(ConfigError, match="reserved"):
        validate_route_groups({"all": RouteGroupConfig(routes=("7",))})

    with pytest.raises(ConfigError, match="one non-empty selector"):
        validate_route_groups({"empty": RouteGroupConfig()})

    with pytest.raises(ConfigError, match="only one selector key"):
        validate_route_groups(
            {"multi": RouteGroupConfig(routes=("7",), route_types=(3,))}
        )

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        validate_route_groups({"bad": RouteGroupConfig(any_of=("missing",))})

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        validate_route_groups({"bad": RouteGroupConfig(all_of=("all", "missing"))})

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        validate_route_groups({"bad": RouteGroupConfig(none_of=("missing",))})

    with pytest.raises(ConfigError, match="cycle"):
        validate_route_groups({"self": RouteGroupConfig(any_of=("self",))})

    with pytest.raises(ConfigError, match="cycle"):
        validate_route_groups(
            {
                "a": RouteGroupConfig(any_of=("b",)),
                "b": RouteGroupConfig(none_of=("a",)),
            }
        )

    with pytest.raises(ConfigError, match="cycle"):
        validate_route_groups(
            {
                "a": RouteGroupConfig(all_of=("b",)),
                "b": RouteGroupConfig(any_of=("c",)),
                "c": RouteGroupConfig(none_of=("a",)),
            }
        )

    with pytest.raises(ConfigError, match="Invalid numeric range"):
        validate_route_groups({"bad_range": RouteGroupConfig(routes=("299-200",))})

    resolved = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))}, _SAMPLE_METADATA
    )
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        resolved.members(("nope",))
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        resolved.contains("nope", "7")


def test_route_groups_agencies_skips_none_values():
    metadata = {
        "r1": {"route_id": "r1", "route_short_name": "1", "route_type": 3, "agency_id": "a1", "agency_name": None},
        "r2": {"route_id": "r2", "route_short_name": "2", "route_type": 3, "agency_id": None, "agency_name": "Alpha"},
        "r3": {"route_id": "r3", "route_short_name": "3", "route_type": 3, "agency_id": None, "agency_name": None},
        "r4": {"route_id": "r4", "route_short_name": "4", "route_type": 3},
    }
    resolved = ResolvedRouteGroups.from_metadata(
        {
            "by_id": RouteGroupConfig(agencies=("a1",)),
            "by_name": RouteGroupConfig(agencies=("Alpha",)),
            "by_both": RouteGroupConfig(agencies=("a1", "Alpha")),
            "none_str": RouteGroupConfig(agencies=("None",)),
        },
        metadata,
    )
    assert resolved.members(("by_id",)) == frozenset({"r1"})
    assert resolved.members(("by_name",)) == frozenset({"r2"})
    assert resolved.members(("by_both",)) == frozenset({"r1", "r2"})
    assert resolved.members(("none_str",)) == frozenset()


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
        "non_bus": RouteGroupConfig(none_of=("buses",)),
    }
    resolved = ResolvedRouteGroups.from_metadata(groups, metadata)
    assert resolved.members(("buses",)) == frozenset({"bus_np"})
    assert resolved.members(("non_bus",)) == frozenset({"rail_np", "bool_bad"})
