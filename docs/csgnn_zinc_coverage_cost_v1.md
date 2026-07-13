# CSGNN ZINC Coverage-Cost V1

## 1. Purpose

D.11E selects dataset-specific structural parameters for a future ZINC-12K pilot. It chooses the geodesic path-structure radius `K` and maximum chordless-cycle structure length `R` from topology and compiler cost statistics only.

## 2. Why K/R Are Selected Without Labels

The selection gate is a preprocessing and resource audit. It does not read labels, validation MAE, test MAE, neural predictions, optimizer state, or training outcomes.

## 3. ZINC Source Provenance

The runner searches only configured local ZINC roots and uses the installed `torch_geometric.datasets.ZINC` API when local raw or processed files already exist. Automatic download is prohibited.

## 4. Label Firewall

Structure records contain `dataset_id`, `split`, `graph_index`, `num_nodes`, `original_edge_index`, `original_edge_attr_digest_or_null`, and `source_graph_digest`. Access to `y`, `label`, `target`, `mae`, validation metrics, and test metrics raises `LabelAccessForbidden`.

## 5. One-Pass K4/R10 Compilation

Each graph is compiled once with `csgnn_structural_compiler_v4` at `K=4` and `R=10`. Smaller K/R candidates are derived by deterministic filtering of exact-hop levels and chordless-cycle lengths.

## 6. Path Coverage Definition

For each graph and hop `j=2,3,4`, the audit counts exact-hop support pairs. Global train coverage at K is the cumulative support count through K divided by the cumulative count through Kmax.

## 7. K Elbow Rule

Select K=2 when the K=3 increment is below 0.05. Otherwise select K=3 when the K=4 increment is below 0.05. Otherwise select K=4.

## 8. Cycle Incidence Coverage

For each cycle length `l=3..10`, the audit records witness counts and raw node-cycle incidences. Global train cycle coverage at R is cumulative incidence through R divided by cumulative incidence through Rmax.

## 9. R 95% Rule

Select the smallest candidate R with at least 0.95 train cycle-incidence coverage, subject to complete train compilation and V4 hard-budget p99 checks. If no smaller candidate satisfies the threshold, R=10 is selected only when compilation is complete.

## 10. Compiler Budgets

Budgets are read from `configs/csgnn_structural_compiler_v4.yaml`. No budget is increased automatically and no partial witness set enters coverage statistics.

## 11. Cost Telemetry

Telemetry records topology projection, path compilation, cycle compilation, validation, total compile time, BFS queue pops, examined distance pairs, DFS states, estimated payload bytes, wall time, CPU time, and peak RSS. Timing is excluded from semantic hashes.

## 12. Serialization Sample

The audit serializes a deterministic, nonreusable sample under `results/csgnn/zinc_coverage_cost_v1/.../temporary_serialization_sample/`, measures the serialized-to-estimated payload ratio, validates inventory, and removes the temporary artifact directory. Timing is telemetry and is not part of the semantic report.

## 13. Future Cache Estimate

The future V4 cache size estimate is the selected semantic payload sum multiplied by the audit-only serialized-to-estimated payload ratio. It is a range estimate, not an exact cache-size claim.

## 14. Cross-Split Structural Shift

After train K/R are frozen, validation and test topology statistics are reported. A review flag is raised when validation or test p99 cost exceeds train p99 by more than factor 2.0.

## 15. Selected K/R

The selected K and R are written to `selected_structure_config.json` after a complete train split scan. If the local ZINC source is absent, selection remains incomplete.

## 16. Structural Presentation Aliases

Presentation aliases are:

- `base_gine`: Base GINE
- `hop_gine_geodesic`: CSGNN-P
- `cc_witness_gine`: CSGNN-C
- `full_csgnn_geodesic_cc`: CSGNN-Full
- `parameter_matched_base_gine`: Parameter-Matched Base

Aliases do not enter neural or V4 structural identity.

## 17. Claim Boundaries

The selected K controls the geodesic path-structure radius. The selected R controls the maximum chordless-cycle structure length. The audit does not claim chemical optimality, universal expressivity benefit, or predictive improvement.

## 18. What Remains Unapproved

The real dataset neural adapter, reusable V4 cache build, neural training, CUDA execution, optimizer construction, and paper exact reproduction remain unapproved.

## 19. Next Gate

The next phase is D.11F: ZINC dataset adapter and V4 cache-build gate.
