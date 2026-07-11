from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

CC_COUNT_METADATA_SEMANTICS_VERSION = 2
LEGACY_CC_MEMBERSHIPS_SEMANTICS = "directed_cycle_co_membership_pair_occurrences"
UNKNOWN_CC_COUNT = "not_recorded"


def num_raw_cycle_node_incidences(cycles: Sequence[Sequence[int]]) -> int:
    return sum(len(cycle) for cycle in cycles)


def num_directed_cycle_co_membership_pair_occurrences(cycles: Sequence[Sequence[int]]) -> int:
    return sum(len(cycle) * (len(cycle) - 1) for cycle in cycles)


def num_unique_node_length_memberships(binary_cycle_length_feature: torch.Tensor) -> int:
    return int(torch.count_nonzero(binary_cycle_length_feature).item())


def node_feature_only_serialized_cc_support_edges() -> int:
    return 0


def cc_count_metrics_from_cycles(
    cycles: Sequence[Sequence[int]],
    binary_cycle_length_feature: torch.Tensor,
    *,
    num_serialized_cc_support_edges: int = 0,
) -> dict[str, int]:
    return {
        "num_raw_cycle_node_incidences": num_raw_cycle_node_incidences(cycles),
        "num_unique_node_length_memberships": num_unique_node_length_memberships(binary_cycle_length_feature),
        "num_directed_cycle_co_membership_pair_occurrences": num_directed_cycle_co_membership_pair_occurrences(cycles),
        "num_serialized_cc_support_edges": int(num_serialized_cc_support_edges),
    }


def normalize_cc_count_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    legacy_present = "num_cc_memberships" in metadata
    precise_present = "num_directed_cycle_co_membership_pair_occurrences" in metadata
    normalized: dict[str, Any] = {
        "cc_count_metadata_semantics_version": CC_COUNT_METADATA_SEMANTICS_VERSION,
    }

    if precise_present:
        precise_value = int(metadata["num_directed_cycle_co_membership_pair_occurrences"])
    else:
        precise_value = UNKNOWN_CC_COUNT

    if legacy_present:
        legacy_value = int(metadata["num_cc_memberships"])
        normalized.update(
            {
                "legacy_num_cc_memberships": legacy_value,
                "legacy_num_cc_memberships_semantics": LEGACY_CC_MEMBERSHIPS_SEMANTICS,
                "legacy_num_cc_memberships_deprecated": True,
            }
        )
        if precise_present and legacy_value != precise_value:
            raise ValueError(
                "num_cc_memberships disagrees with "
                "num_directed_cycle_co_membership_pair_occurrences"
            )
        precise_value = legacy_value

    normalized["num_directed_cycle_co_membership_pair_occurrences"] = precise_value
    normalized["cc_count_metadata_status"] = "ok" if legacy_present or precise_present else UNKNOWN_CC_COUNT
    return normalized


def future_manifest_cc_count_fields(
    *,
    num_raw_cycle_node_incidences: int,
    num_unique_node_length_memberships: int,
    num_directed_cycle_co_membership_pair_occurrences: int,
    num_serialized_cc_support_edges: int,
    include_legacy_alias: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "num_raw_cycle_node_incidences": int(num_raw_cycle_node_incidences),
        "num_unique_node_length_memberships": int(num_unique_node_length_memberships),
        "num_directed_cycle_co_membership_pair_occurrences": int(
            num_directed_cycle_co_membership_pair_occurrences
        ),
        "num_serialized_cc_support_edges": int(num_serialized_cc_support_edges),
        "cc_count_metadata_semantics_version": CC_COUNT_METADATA_SEMANTICS_VERSION,
    }
    if include_legacy_alias:
        payload["num_cc_memberships"] = int(num_directed_cycle_co_membership_pair_occurrences)
        payload[
            "num_cc_memberships_deprecated_alias_for"
        ] = "num_directed_cycle_co_membership_pair_occurrences"
    return payload
