# CSGNN Structural Compiler V4

## 1. Compiler scope

V4 compiles structural payloads only. It does not implement a neural model, cycle-token message passing, training, evaluation, or dataset cache construction.

## 2. Relation to corrected theory

The D.11A lock states that shortest chordless-path distance equals ordinary shortest-path distance. V4 therefore treats the path channel as exact-hop support and treats cycle witnesses as the explicit source of any additional structural signal.

## 3. Why exact-hop BFS is theory-aligned

For each destination node `v`, V4 stores `S_j(v) = {u : d_G(u,v)=j}` for `j=2..K`. Truncated BFS gives exactly those strata without enumerating induced paths.

## 4. Original-edge preservation

V4 never emits a replacement or pruned original `edge_index`. The original directed edge count and digest are recorded, and every structural undirected edge keeps its original directed-edge indices.

## 5. Topology projection policy

The structural topology is deterministic simple-undirected topology derived from directed or bidirectional input edges. Self-loops are excluded from structural witness extraction but remain part of original-edge provenance. Parallel edges are coalesced structurally while retaining full directed-index mappings.

## 6. Exact-hop payload

`hop_edge_index_by_level[j]` stores `[source, destination]` pairs for exact graph distance `j`, sorted by destination then source. Hop 1 is omitted because the future GINE edge channel handles original-edge messages.

## 7. Chordless-cycle definition

A witness is a simple induced cycle of length `3..R`: all vertices are distinct, consecutive vertices are adjacent, the final vertex closes to the first, and no nonconsecutive vertices in the cycle are adjacent.

## 8. Canonicalization

V4 enumerates all cyclic rotations of a cycle and of its reversal, then chooses the lexicographically minimum tuple. Cycles are sorted by length and canonical tuple, and local cycle IDs are assigned in that order.

## 9. Cycle-node incidence

The cycle payload stores `cycle_nodes_flat`, `cycle_node_ptr`, `cycle_lengths`, and `cycle_incidence_index`, where incidence row 0 is graph node ID and row 1 is local cycle ID.

## 10. Cycle-edge original-index mapping

`undirected_edge_pairs`, `undirected_edge_original_directed_ptr`, and `undirected_edge_original_directed_indices` map structural edges back to all original directed edge indices. `cycle_edge_undirected_ids` follows canonical cycle order for future edge-feature aggregation.

## 11. Artifact schema V4

Artifacts contain `schema`, `source_graph`, `semantic_spec`, `payload`, `statistics`, `telemetry`, and `integrity`. Schema version is `4`, compiler ID is `csgnn_structural_compiler_v4`, and compiler version is `csgnn_structural_compiler_v4_1`.

## 12. Semantic identity

The semantic hash includes payload-affecting compiler fields such as K, R, topology projection, path ordering, cycle representation, canonicalization, and incidence convention. It excludes aliases, model dimensions, dropout, optimizer, labels, timestamps, hostnames, paths, and telemetry.

## 13. Cache lifecycle

D.11B implements only fixture-cache lifecycle. Build requires `allow_build=True`; validate and load never build or repair; schema, semantic, and scope mismatches fail closed. The reserved real cache root `cache/csgnn/prepared_v4/` is not created.

## 14. Budget fail-closed policy

Cycle enumeration has explicit budgets for DFS states, cycle count, raw incidences, cycle-edge occurrences, and optional time. Budget exhaustion raises `CycleEnumerationBudgetExceeded` and returns no complete artifact.

## 15. Telemetry

Telemetry records BFS queue pops, distance pairs examined, DFS states, closed candidates, chord rejections, duplicate canonical cycles, compilation timing, and estimated payload bytes. Telemetry is excluded from semantic identity.

## 16. Named fixture results

The validator covers isolated node, single edge, P4, K1,3, triangle, square, square plus diagonal, K4, two disjoint cycles, naphthalene topology, self-loop, and duplicate directed-edge fixtures.

## 17. Naphthalene case

The naphthalene fixture has two chordless six-cycle witnesses. The outer length-10 perimeter is excluded because the shared bond is a chord. No original bond is removed.

## 18. Relabeling equivariance

Fixture checks compile original and permuted graphs, invert the permutation, and compare exact-hop supports, canonical cycle witnesses, incidence, and cycle-edge mapping at the structural level.

## 19. What V4 does not implement

V4 does not implement the future neural adapters, cycle-token message passing, K/R label-free selection, deterministic CS-WL experiments, real dataset cache builds, or MolHIV/ZINC runner integration.

## 20. Next phase: D.11C deterministic CS-WL

D.11C should use this compiler to run deterministic refinement experiments. It should not be started automatically by the V4 implementation phase.
