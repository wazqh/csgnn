# MolHIV CC Metadata Semantics

## Scope

This note defines count metadata for current MolHIV V3 structural caches. It is a metadata/accounting clarification only. It does not change model inputs, adapters, preprocessing tensors, cache schema version 3, preprocessing version `molhiv_cem_v3_semantic_cache`, artifact format, cache roots, or structural config hashes.

## Precise counts

For an enumerated cycle list `C`:

- `num_raw_cycle_node_incidences`: `sum(len(c) for c in C)`. A node appearing in multiple cycles is counted once per cycle occurrence.
- `num_unique_node_length_memberships`: number of positive entries in the binary node-by-cycle-length feature matrix. A node appearing in multiple cycles of the same length contributes once to that node-length bin.
- `num_directed_cycle_co_membership_pair_occurrences`: `sum(len(c) * (len(c) - 1) for c in C)`. This counts ordered pairs of distinct nodes inside each cycle occurrence.
- `num_serialized_cc_support_edges`: number of serialized CC support edges in the artifact/cache. Current V3 node-feature-only MolHIV caches serialize no CC support edges, so this value is `0`.

The directed co-membership count is not a raw cycle-node incidence count, not a unique directed node-pair count, not a serialized edge count, and not a model message-edge count.

## Legacy alias

Existing full V3 manifests contain `num_cc_memberships`. D.8C-1 established that this legacy field actually records directed cycle co-membership pair occurrences. Readers now normalize it as a deprecated alias for `num_directed_cycle_co_membership_pair_occurrences`.

Normalized metadata exposes:

- `num_directed_cycle_co_membership_pair_occurrences`
- `legacy_num_cc_memberships`, when present
- `legacy_num_cc_memberships_semantics=directed_cycle_co_membership_pair_occurrences`
- `legacy_num_cc_memberships_deprecated=true`
- `cc_count_metadata_semantics_version=2`

If both the legacy and precise fields are present, they must be equal. Disagreement is invalid. If neither field is present, the value remains `not_recorded`; readers do not fabricate a count.

## Model and cache impact

The current MolHIV model consumes node-level CC features:

```text
artifact.payload.cc_features -> Data.ccfeat -> Batch.ccfeat -> MolHIVGINE.forward -> NormalizedCCFeatAdapter.forward
```

The current V3 caches contain no serialized CC edge payload. They contain no `cc_edge_index`, no `cc_support_edge_index`, no cycle-membership edge list, no cycle list, and no cycle-node incidence list. Model predictions are unaffected by renaming or normalizing count metadata because the consumed tensors are unchanged.

No cache rebuild is required. The V3 config hashes remain:

- corrected K3/R6: `bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c`
- reconstruction R11: `e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17`

## D.8C-1 normalized values

Corrected K3/R6:

- `num_raw_cycle_node_incidences=706685`
- `num_unique_node_length_memberships=650730`
- `num_directed_cycle_co_membership_pair_occurrences=3369960`
- `num_serialized_cc_support_edges=0`

Reconstruction R11:

- `num_raw_cycle_node_incidences=748057`
- `num_unique_node_length_memberships=683569`
- `num_directed_cycle_co_membership_pair_occurrences=3686890`
- `num_serialized_cc_support_edges=0`

When legacy manifests lack raw and unique counts, validation reports these values as audit-derived provenance rather than writing them into the existing cache roots.

## Future accounting

Future V3 cache manifests write the precise fields above and `cc_count_metadata_semantics_version=2`. `num_cc_memberships` may be retained only as a deprecated compatibility alias, with `num_cc_memberships_deprecated_alias_for=num_directed_cycle_co_membership_pair_occurrences`.

Efficiency and cost accounting must distinguish:

- preprocessing combinatorial statistic: `num_directed_cycle_co_membership_pair_occurrences`
- model-consumed node feature statistic: `num_unique_node_length_memberships`
- serialized CC support edge count: `num_serialized_cc_support_edges=0`
- cache storage: actual serialized CC feature bytes

Directed pair occurrences must not be reported as stored edges or model-consumed message edges.

## Approval boundary

D.8C metadata safety does not approve seed-0 integration or GPU training. Current gate semantics are:

- `cache_rebuild_required_for_cc_metadata_fix=false`
- `seed0_integration_semantically_safe=true`
- `seed0_integration_approved=false`
- `gpu_training_ready=false`
