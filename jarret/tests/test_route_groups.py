"""Unit tests for declarative Route Groups and Zoom Band nesting checks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ..config import ConfigError
from ..route_groups import (
    PartialRouteGroups,
    ResolvedRouteGroups,
    RouteGroupConfig,
    group_classification_dependencies,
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


def test_route_groups_service_levels_selector_and_missing_levels_error():
    groups = {
        "frequent": RouteGroupConfig(service_levels=("frequent",)),
        "regular": RouteGroupConfig(none_of=("shuttle",)),
        "shuttle": RouteGroupConfig(routes=("3011",)),
        "regular_frequent": RouteGroupConfig(all_of=("regular", "frequent")),
    }
    metadata = {
        "301": {"route_id": "301", "route_short_name": "301", "route_type": 0},
        "7": {"route_id": "7", "route_short_name": "7", "route_type": 3},
        "6": {"route_id": "6", "route_short_name": "6", "route_type": 3},
        "3011": {"route_id": "3011", "route_short_name": "3011", "route_type": 3},
    }
    with pytest.raises(ConfigError, match="without Service Level classification"):
        ResolvedRouteGroups.from_metadata(groups, metadata)

    resolved = ResolvedRouteGroups.from_metadata(
        groups,
        metadata,
        route_service_levels={
            "301": "frequent",
            "7": "frequent",
            "6": "all-day",
            "3011": "frequent",
        },
    )
    assert resolved.members(("frequent",)) == frozenset({"301", "7", "3011"})
    assert resolved.members(("regular_frequent",)) == frozenset({"301", "7"})


def test_partial_route_groups_bounds_and_classification_dependencies():
    metadata = {
        "301": {"route_id": "301", "route_short_name": "301", "route_type": 0},
        "7": {"route_id": "7", "route_short_name": "7", "route_type": 3},
        "6": {"route_id": "6", "route_short_name": "6", "route_type": 3},
        "3011": {"route_id": "3011", "route_short_name": "3011", "route_type": 3},
    }
    all_r = frozenset(metadata.keys())
    groups = {
        "shuttle": RouteGroupConfig(routes=("3011",)),
        "regular": RouteGroupConfig(none_of=("shuttle",)),
        "ion": RouteGroupConfig(routes=("301",)),
        "frequent": RouteGroupConfig(service_levels=("frequent",)),
        "regular_frequent": RouteGroupConfig(all_of=("regular", "frequent")),
        "ion_or_frequent": RouteGroupConfig(any_of=("ion", "frequent")),
        "not_frequent": RouteGroupConfig(none_of=("frequent",)),
        "not_not_frequent": RouteGroupConfig(none_of=("not_frequent",)),
        "not_ion_or_frequent": RouteGroupConfig(none_of=("ion_or_frequent",)),
    }

    partial = ResolvedRouteGroups.partial_from_metadata(groups, metadata)
    assert isinstance(partial, PartialRouteGroups)

    # Static groups have certain == possible.
    assert partial.certain(("regular",)) == all_r - {"3011"}
    assert partial.possible(("regular",)) == all_r - {"3011"}
    assert partial.resolve_static(("regular",)) == all_r - {"3011"}

    # service_levels alone is completely unknown before classification.
    assert partial.certain(("frequent",)) == frozenset()
    assert partial.possible(("frequent",)) == all_r

    # all_of(["regular", "frequent"]) excludes 3011 from possible!
    assert partial.certain(("regular_frequent",)) == frozenset()
    assert partial.possible(("regular_frequent",)) == frozenset({"301", "7", "6"})

    # any_of(["ion", "frequent"]) guarantees 301 and could be anything.
    assert partial.certain(("ion_or_frequent",)) == frozenset({"301"})
    assert partial.possible(("ion_or_frequent",)) == all_r

    # none_of a level flips (certain, possible): (all - all, all - empty) = (empty, all).
    assert partial.certain(("not_frequent",)) == frozenset()
    assert partial.possible(("not_frequent",)) == all_r

    # Nested none_of stays exact: not(not(frequent)) = (empty, all).
    assert partial.certain(("not_not_frequent",)) == frozenset()
    assert partial.possible(("not_not_frequent",)) == all_r

    # none_of(any_of(["ion", "frequent"])) definitely excludes 301 from possible.
    assert partial.certain(("not_ion_or_frequent",)) == frozenset()
    assert partial.possible(("not_ion_or_frequent",)) == frozenset({"7", "6", "3011"})

    # resolve_static rejects any group where certain != possible.
    with pytest.raises(ConfigError, match="depends on classification"):
        partial.resolve_static(("regular_frequent",))
    with pytest.raises(ConfigError, match="depends on classification"):
        partial.resolve_static(("not_frequent",))

    # Classification dependencies track direct and transitive references.
    assert group_classification_dependencies(groups, ("all", "regular", "ion")) == frozenset()
    assert group_classification_dependencies(groups, ("frequent",)) == frozenset({"service_levels"})
    assert group_classification_dependencies(groups, ("regular_frequent",)) == frozenset({"service_levels"})
    assert group_classification_dependencies(groups, ("ion_or_frequent",)) == frozenset({"service_levels"})
    assert group_classification_dependencies(groups, ("not_not_frequent",)) == frozenset({"service_levels"})
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        group_classification_dependencies(groups, ("missing",))


def test_route_groups_stopping_patterns_selector_bounds_and_dependencies():
    metadata = {
        "301": {"route_id": "301", "route_short_name": "301", "route_type": 0},
        "201": {"route_id": "201", "route_short_name": "201", "route_type": 3},
        "302": {"route_id": "302", "route_short_name": "302", "route_type": 3},
        "7": {"route_id": "7", "route_short_name": "7", "route_type": 3},
        "3011": {"route_id": "3011", "route_short_name": "3011", "route_type": 3},
    }
    all_r = frozenset(metadata.keys())
    groups = {
        "shuttle": RouteGroupConfig(routes=("3011",)),
        "regular": RouteGroupConfig(none_of=("shuttle",)),
        "express": RouteGroupConfig(stopping_patterns=("limited-stop-express",)),
        "intercity": RouteGroupConfig(stopping_patterns=("inter-city",)),
        "regular_express": RouteGroupConfig(all_of=("regular", "express")),
        "not_express": RouteGroupConfig(none_of=("express",)),
        "not_not_express": RouteGroupConfig(none_of=("not_express",)),
        "fast_or_ic": RouteGroupConfig(any_of=("regular_express", "intercity")),
    }

    with pytest.raises(ConfigError, match="without Stopping Pattern detection"):
        ResolvedRouteGroups.from_metadata(groups, metadata)

    partial = ResolvedRouteGroups.partial_from_metadata(groups, metadata)
    assert partial.certain(("express",)) == frozenset()
    assert partial.possible(("express",)) == all_r
    assert partial.certain(("regular_express",)) == frozenset()
    assert partial.possible(("regular_express",)) == all_r - {"3011"}
    with pytest.raises(ConfigError, match="depends on classification"):
        partial.resolve_static(("express",))
    with pytest.raises(ConfigError, match="depends on classification"):
        partial.resolve_static(("regular_express",))

    assert group_classification_dependencies(groups, ("express",)) == frozenset(
        {"stopping_patterns"}
    )
    assert group_classification_dependencies(groups, ("regular_express",)) == frozenset(
        {"stopping_patterns"}
    )
    assert group_classification_dependencies(groups, ("not_not_express",)) == frozenset(
        {"stopping_patterns"}
    )
    assert group_classification_dependencies(groups, ("fast_or_ic",)) == frozenset(
        {"stopping_patterns"}
    )

    resolved = ResolvedRouteGroups.from_metadata(
        groups,
        metadata,
        route_stopping_patterns={
            "301": "conventional",
            "201": "limited-stop-express",
            "302": "limited-stop-express",
            "3011": "limited-stop-express",
            # Route "7" omitted (e.g. detect=false and no manual override): matches nothing.
        },
    )
    assert resolved.members(("express",)) == frozenset({"201", "302", "3011"})
    assert resolved.members(("regular_express",)) == frozenset({"201", "302"})
    assert resolved.members(("intercity",)) == frozenset()
    assert resolved.members(("not_express",)) == frozenset({"301", "7"})
