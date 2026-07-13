# Deterministic CS-WL Result Schema

## Semantic JSON

`dataset_manifest.json` records run ID, source audit results, execution approvals, source SHA-256 values, graph counts, pair counts, node/edge distributions, and collection digests.

`p4_star_counterexample.json` records method signature equality for P4 versus K1,3, plus the round-by-round shortest-path/stratified equality check.

`small_graph_theory_check.json` records graph scope, K values, failures, shortest-path/stratified equivalence, Full-refines-Hop, and completion status.

`round_partition_audit.json` records node and cycle partition-change booleans by round for each dataset/method/K/R key.

`refinement_relation_audit.json` records exact partition equality/refinement checks and CC-witness versus CC-length relation counts.

`strictness_witnesses.json` records strict graph-level witnesses only when Hop collides, Full separates, the pair is in scope, and signatures are exact.

`shrikhande_rook_encoding_audit.json` records generated graph parameters, per-method pair results, histograms, cycle counts, and incidence statistics.

`deterministic_cswl_gate.json` records validator gate booleans and derived statuses.

## Semantic CSV

`method_configurations.csv` fields: `dataset_id`, `method`, `K`, `R`, `not_mainline`, `approved`.

`method_summary.csv` fields: `dataset_id`, `method`, `K`, `R`, `graph_count`, `unique_graph_signature_count`, `collision_group_count`, `colliding_graph_count`, `colliding_nonisomorphic_pair_count`, `largest_collision_group`, `stabilization_round_distribution`, `runtime_sec`, `peak_cpu_rss`, `cycle_witness_count`, `node_cycle_incidence_count`.

The semantic summary keeps `runtime_sec` and `peak_cpu_rss` columns for schema compatibility, but their values are the deterministic marker `see_runtime_telemetry`. Numeric timing and RSS values are recorded only in `runtime_telemetry.csv`, which is excluded from semantic bundle hashes.

`collision_groups.csv` fields: `dataset_id`, `method`, `K`, `R`, `signature_sha256`, `bucket_size`, `graph_ids`.

`pair_results.csv` fields: `dataset_id`, `pair_id`, `method`, `K`, `R`, `left_graph_id`, `right_graph_id`, `distinguished`, `stabilization_round`, `left_signature_sha256`, `right_signature_sha256`.

## Telemetry CSV

`runtime_telemetry.csv` fields: `dataset_id`, `method`, `K`, `R`, `runtime_sec`, `peak_cpu_rss`.

`compiler_budget_events.csv` fields: `dataset_id`, `graph_id`, `budget_name`, `error`, `K`, `R`.

Telemetry is nonsemantic and excluded from bundle hashes.

## Hash Rules

Every semantic file is written deterministically. `semantic_result_manifest.json` stores SHA-256 for semantic files and a bundle hash computed over the semantic file-hash map. Runtime telemetry and compiler budget telemetry are excluded from that bundle.

Accepted outputs record the two source run bundle digests after equality is verified. Timestamps, hostnames, CUDA state, and runtime duration are not semantic fields.
