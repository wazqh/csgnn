# CSGNN Coverage-Cost Result Schema V1

## JSON Outputs

`zinc_source_audit.json` records dataset id, implementation, root, subset flag, split names, graph counts, raw and processed inventories, source digests, topology distributions, feature presence, and label/firewall booleans.

`selected_structure_config.json` records dataset id, source digest, selection split, selected K/R, coverage definitions, selection rules, train coverage tables, candidate grids, compiler identity, artifact schema version, `selection_record_sha256`, presentation aliases, and label/metric access booleans.

`cross_split_structure_report.json` records frozen selected K/R, validation/test structural summaries, compiler failure counts, estimated payload distributions, and `cross_split_structural_shift`.

`serialization_sample_report.json` records audit-only scope, sample graph indices, sample payload bytes, serialized bytes, serialized-to-estimated payload ratio, inventory, and temporary-directory removal. Timing is telemetry and is excluded from semantic provenance.

`future_cache_size_estimate.json` records sample payload and serialized bytes, overhead ratios, estimated full payload bytes, estimated serialized range, method, sample count, and selected K/R.

`coverage_cost_semantic_manifest.json` schema version 2 records each semantic output as `relative_path`, `size_bytes`, `raw_sha256`, `canonical_semantic_sha256`, and `semantic_role`. `raw_sha256` is the SHA-256 of exact file bytes. `canonical_semantic_sha256` is the SHA-256 of schema-canonicalized content. The manifest excludes telemetry outputs and excludes itself from its file list.

`coverage_cost_gate.json` records validator gate booleans and side-effect booleans.

## CSV Outputs

`graph_structure_records.csv` has one row per graph with:

`dataset_id`, `split`, `graph_index`, `state`, `num_nodes`, `directed_edge_count`, `source_graph_digest`, `original_edge_attr_digest_or_null`, `hop_pair_count_by_level`, `cycle_count_by_length`, `cycle_incidences_by_length`, `num_cycles`, `num_raw_cycle_node_incidences`, `num_unique_nodes_in_cycles`, `num_cycle_edge_occurrences`, `estimated_payload_bytes`, `dfs_states`, `cycle_candidates_closed`, `cycle_candidates_rejected_by_chord`, `budget_status`, `budget_name_exceeded`, `budget_value`, `observed_value`, `artifact_semantic_sha256`.

`path_coverage_by_K.csv` has:

`split`, `K`, `cumulative_hop_pair_count_K`, `denominator_Kmax`, `path_endpoint_coverage`, `incremental_path_coverage`, `status`.

`cycle_coverage_by_R.csv` has:

`split`, `R`, `cumulative_cycle_incidences_R`, `denominator_Rmax`, `cycle_incidence_coverage`, `zero_cycle_graph_count`, `zero_cycle_graph_fraction`, `status`.

`graph_compiler_telemetry.csv` has:

`split`, `graph_index`, `topology_projection_sec`, `path_compilation_sec`, `cycle_compilation_sec`, `semantic_validation_sec`, `total_compilation_sec`, `num_bfs_queue_pops`, `num_distance_pairs_examined`, `num_dfs_states`, `estimated_payload_bytes`.

`compiler_budget_events.csv` uses the graph-record failure fields for budget exceeded rows.

## Hash Rules

Semantic hashes use canonical JSON with sorted keys and compact separators. Timing, CPU RSS, host details, and telemetry CSV/JSON outputs do not enter the semantic selection digest. Presentation aliases are allowed metadata and do not alter neural model identity or V4 structural identity.
