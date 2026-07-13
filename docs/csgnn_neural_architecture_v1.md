# CSGNN Neural Architecture V1

## 1. Scope

D.11D implements only the reusable CSGNN witness-incidence neural core over pre-encoded hidden-dimensional node and original-edge features. It does not implement dataset adapters, molecular encoders, prediction heads, losses, optimizers, training loops, GPU execution, or real dataset cache loading/building.

## 2. Upstream theory and deterministic gates

The core is gated by `configs/csgnn_paper_mainline_v1.yaml`, `configs/csgnn_structural_compiler_v4.yaml`, and `configs/csgnn_deterministic_cswl_v1.yaml`. The accepted deterministic result bundle records that shortest-path k-hop and stratified CP agree on checked configurations, Full CS-WL refines or equals Hop on checked configurations, the EXP finite-benchmark witness exists at K=2 and R=5, and strictness remains finite-benchmark only.

## 3. Pre-encoded input boundary

Inputs are `node_hidden [N,H]`, `original_edge_index [2,E]`, `original_edge_hidden [E,H]`, and `graph_batch [N]`. Dataset-specific `AtomEncoder`, `BondEncoder`, categorical feature parsing, task heads, and losses are intentionally outside this module.

## 4. V4 neural batch format

`CSGNNGraphInputV4` and `CSGNNBatchV4` live in `codes/csgnn/neural_batch_v4.py`. Collation offsets node ids, cycle ids, undirected structural-edge ids, and original directed-edge ids. Validation rejects schema mismatches, digest mismatches, missing hop levels, hop 1 payloads, malformed incidence, invalid edge mappings, and cross-graph structural references.

## 5. Original-edge GINE channel

`GINEBaseBlockV1` always consumes the original directed edge channel. Structural artifacts never replace `original_edge_index`; all variants share the same base stack implementation.

## 6. Geodesic hop channel

`GeodesicHopAdapterV1` consumes exact-hop support for `j=2..K`. Each hop is projected by a hop-specific MLP, normalized by LayerNorm, scaled by a direct learnable gate initialized to `0.1`, and masked after projection, bias, normalization, and gate. Unsupported rows receive bitwise exact zero delta.

## 7. Cycle witness token

`CycleWitnessAdapterV1` builds one token per canonical V4 cycle from node-projection sums, cycle-edge projection sums, and an explicit cycle-length embedding. Token construction is synchronous from `h_t`; there is no LSTM, persistent recurrent cycle state, clique edge construction, or length-only replacement.

## 8. Cycle-edge feature aggregation

Each undirected structural edge averages all mapped original directed edge hidden vectors. Empty mappings and out-of-range original edge references fail closed. The aggregation is nonparametric and retains mapping multiplicity in diagnostics.

## 9. Cycle-to-node incidence aggregation

Cycle tokens are summed by node-cycle incidence, projected by an incidence MLP, normalized, gated, and masked after all biased transforms. Nodes with no incident cycle witnesses receive bitwise exact zero cycle delta.

## 10. Per-layer fusion

Each layer computes `base_next` and structural deltas from the same `h_t`, then returns `base_next + path_delta + cycle_delta`. Path and cycle branches are independently disableable. No final LayerNorm is applied after structural addition, preserving exact Base behavior when structural gates or supports are zero.

## 11. Exact-zero support behavior

Support masks are applied after projection, MLP bias, LayerNorm, and gate. Fixture tests require exact zero path and cycle deltas on unsupported nodes.

## 12. Base preservation

With identical Base weights and all structural gates set exactly to zero, Full produces bitwise identical node and graph outputs to Base.

## 13. Main variants

The factory exposes exactly `base_gine`, `hop_gine_geodesic`, `cc_witness_gine`, `full_csgnn_geodesic_cc`, and `parameter_matched_base_gine`. Old MolHIV variants and CC-length variants are not exposed through this core.

## 14. Parameter-matched Base

`parameter_matched_base_gine` instantiates the same structural parameter module topology as Full, but routes only node-local `h_t` through local surrogate paths. It is a capacity control, not a structural baseline, and does not read V4 hop/cycle payload fields.

## 15. Architecture identity

`CSGNNNeuralArchitectureSpecV1` and helpers in `codes/csgnn/neural_identity_v1.py` hash semantic architecture fields. Variant, K, R, hidden dimension, and layer count alter identity. Dataset paths, aliases, optimizer choices, batch size, timestamps, hostnames, and telemetry do not.

## 16. Parameter/activity accounting

`parameter_count_report` reports total, base, path, cycle, readout, and other trainable parameters. `parameter_activity_report` classifies trainable tensors after backward as active when gradients are finite and nonzero.

## 17. Fixture validation

The validation-only fixture profile is `H=16`, `L=2`, `K=3`, `R=6`, `dropout=0.0`, gates initialized to `0.1`, and sum readout. This is not a selected training profile.

## 18. Permutation equivariance

Tests cover node relabeling, graph-order batching, graph readout invariance, edge ordering consistency, and cycle-local identity handling.

## 19. Claim boundaries

The path branch is a neural shortest-path k-hop baseline and is not claimed support-wise stronger than KPGNN. CC-witness is richer than static length bins by construction, but D.11C did not establish universal graph-level superiority of witness over length bins. Neural performance is untested; no SOTA, predictive improvement, universal strictness, or exact paper reproduction claim is allowed.

## 20. What remains unimplemented

Dataset adapters, real V4 cache loading/building, feature encoders, prediction heads, losses, optimizers, training loops, coverage-cost selection, and final benchmark execution remain unimplemented.

## 21. Next phase: D.11E coverage-cost selection

D.11E should perform label-free coverage-cost selection before any dataset adapter or training gate is considered.
