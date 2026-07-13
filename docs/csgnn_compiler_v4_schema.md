# CSGNN Compiler V4 Schema

## Artifact Sections

Top-level sections are `schema`, `source_graph`, `semantic_spec`, `payload`, `statistics`, `telemetry`, and `integrity`.

## Schema

`artifact_schema_version`: integer, must be `4`.
`compiler_id`: string, must be `csgnn_structural_compiler_v4`.
`compiler_version`: string, must be `csgnn_structural_compiler_v4_1`.

## Source Graph

`graph_index`: integer or string local graph identifier.
`num_nodes`: integer.
`original_directed_edge_count`: integer.
`simple_undirected_edge_count`: integer.
`original_edge_index_sha256`: SHA-256 over canonical JSON containing `num_nodes` and original directed edges in input order.
`original_edge_attr_sha256_or_null`: SHA-256 over canonical edge attributes, or null.
`simple_undirected_topology_sha256`: SHA-256 over canonical JSON containing `num_nodes` and sorted undirected edge pairs.

## Semantic Spec

`canonical_spec`: mapping containing artifact schema, compiler identity, topology policies, path representation, hop start/end, pair direction, path ordering, cycle representation, cycle length bounds, canonicalization, cycle ordering, incidence convention, edge-reference policy, original-edge retention, and false label/node-feature/edge-feature extraction flags.

`canonical_semantic_spec_json`: canonical compact JSON string for `canonical_spec`.

`semantic_spec_sha256`: SHA-256 of `canonical_semantic_spec_json`.

`preprocessing_id`: `exact_hops_2_<K>__cc_witness_len3_<R>__incidence_edges_v4`.

## Payload

`hop_edge_index_by_level`: mapping from string hop level to shape `[2, E_j]` integer arrays. Row 0 is source node, row 1 is destination node. Columns are sorted by destination then source. Stored levels are exactly `2..K`.

`undirected_edge_pairs`: shape `[2, U]` integer array. Row 0 is lower endpoint and row 1 is higher endpoint. Columns are lexicographic undirected structural-edge order.

`undirected_edge_original_directed_ptr`: length `U+1` integer CSR pointer into `undirected_edge_original_directed_indices`.

`undirected_edge_original_directed_indices`: flattened integer original directed-edge indices for each structural edge.

`cycle_nodes_flat`: flattened canonical cycle node sequence, integer length `M`.

`cycle_node_ptr`: length `C+1` integer CSR pointer into `cycle_nodes_flat`.

`cycle_lengths`: length `C` integer array.

`cycle_incidence_index`: shape `[2, M]` integer array. Row 0 is graph node ID and row 1 is local cycle ID.

`cycle_edge_undirected_ids`: length `M` integer array. For each cycle, entries follow canonical cycle order and map `(v_i, v_{i+1 mod |C|})` to local undirected structural-edge ID.

Prohibited payload keys are `pruned_edge_index`, `reduced_original_edge_index`, `removed_chord_edges`, `deleted_bond_indices`, `cc_edge_index`, `cycle_clique_edge_index`, `all_pairs_within_cycle`, and `directed_cycle_comembership_edges`.

## Statistics

Required path statistics are `num_hop_support_pairs_by_level`, `num_total_hop_support_pairs`, `num_nodes_with_empty_support_by_level`, `maximum_reached_hop`, `path_representation`, and `path_semantics`.

Required cycle statistics are `num_cycles`, `num_cycles_by_length`, `num_raw_cycle_node_incidences`, `num_unique_nodes_in_any_cycle`, `num_unique_node_length_memberships`, `num_cycle_edge_occurrences`, `num_unique_undirected_edges_used_by_cycles`, `num_graph_nodes_with_zero_cycle_incidence`, `num_duplicate_cycles_removed_during_canonicalization`, and `num_serialized_cc_support_edges`.

For V4 witness incidence, `num_serialized_cc_support_edges` is `0`, and `num_cycle_edge_occurrences` equals `num_raw_cycle_node_incidences`.

## Telemetry

Telemetry fields are `num_bfs_queue_pops`, `num_distance_pairs_examined`, `num_dfs_states`, `num_cycle_candidates_closed`, `num_cycle_candidates_rejected_by_chord`, `num_duplicate_canonical_cycles_seen`, `path_compilation_sec`, `cycle_compilation_sec`, `serialization_sec`, `validation_sec`, `total_compilation_sec`, `estimated_payload_bytes`, and `serialized_artifact_bytes`.

Telemetry is nonsemantic and excluded from semantic hashes.

## Integrity

`payload_semantic_sha256`: SHA-256 over canonical descriptors containing array names, dtypes, shapes, and raw canonical array values in stable sorted key order.

`metadata_sha256`: SHA-256 over `schema`, `source_graph`, `semantic_spec`, and `statistics`.

`artifact_complete`: boolean, must be true for load or validation.

Container byte ordering is not used for semantic integrity.

## Fixture Cache Manifest

Manifest fields are `cache_schema_version`, `compiler_id`, `compiler_version`, `preprocessing_id`, `semantic_spec_sha256`, `cache_scope`, `expected_graph_count`, `artifact_count`, `graph_indices`, `graph_indices_sha256`, `build_status`, `cache_complete`, `created_git_commit`, `created_git_tree`, `created_worktree_dirty`, aggregate semantic statistics, aggregate telemetry, `artifact_files`, and `manifest_integrity_sha256`.

Allowed D.11B scopes are `synthetic_fixture` and `bounded_unit_fixture`. `full_dataset`, `training_dataset`, and `production` are rejected.
