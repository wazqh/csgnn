# CSGNN Paper Mainline Experiment Lock

## 1. Why the mainline changed

The completed MolHIV pilot stopped the current BFS K3/R6 augmentation and the current R11 length-bin reconstruction as candidate routes. Those results are negative design evidence only. They are not final-seed evidence, not evidence for exact paper reproduction, and not evidence against chordless witness aggregation in general.

## 2. Corrected theoretical dependency

The corrected dependency is metric-first: every shortest walk is chordless, so the shortest chordless-path distance equals ordinary graph distance. The global set of chordless paths determines a graph only trivially because every edge is already a length-1 chordless path.

## 3. Why flat CP is invalid

Flat aggregation over all chordless-path co-memberships loses distance strata. Under the documented k condition it can collapse P4 and K1,3, so it is not approved for the main model.

## 4. Why geodesic strata equal k-hop strata

Exact strata defined by chordless geodesic distance are ordinary exact-hop strata. Truncated BFS is therefore an allowed implementation of the path channel.

## 5. Where additional expressiveness can arise

Any additional empirical separation must come from an explicitly specified chordless-cycle witness encoding. The general strictness claim remains disabled until a deterministic audit verifies a concrete encoding and graph-family separation.

## 6. Original-edge preservation

CSGNN retains all original graph edges and prunes only redundant higher-order structural witnesses. No molecular bond removal claim is allowed.

## 7. New cycle-witness architecture

The intended main representation is chordless cycle witness incidence. Canonical induced cycles of length 3..R are invariant to cyclic rotation and orientation reversal, duplicates are forbidden, and cycle identity is retained until node-incidence aggregation. Unsupported nodes receive an exact-zero cycle update.

## 8. Main variants

The exact main variants are `base_gine`, `hop_gine_geodesic`, `cc_witness_gine`, `full_csgnn_geodesic_cc`, and `parameter_matched_base_gine`. None are approved for training in D.11A.

## 9. Deprecated MolHIV reconstructions

The deprecated negative controls are `corrected_full_cem_K3_R6`, `reconstruction_gine_cc_lenbin_R11`, `full_cem_bfs_cc`, `paperlike_gin_cc_R11`, and `legacy_csgnn_original`. They remain as historical references only.

## 10. Deterministic CS-WL experiments

Stage D.11C must run before any neural pilot. It covers 1-WL, flat-CP, shortest-path k-hop, stratified-CP, CC-length, CC-witness-incidence, and full stratified-CP plus CC-witness refinements on P4 vs K1,3, Graph8c, EXP pairs, strongly regular families, and Shrikhande vs 4x4 rook.

## 11. K/R coverage-cost selection

K candidates are [2, 3, 4]. R candidates are [4, 5, 6, 8, 10]. Selection is label-free and must not use validation or test metrics. Historical k=11 is not an automatic default.

## 12. ZINC-first neural protocol

Stage 1 is a ZINC-12K pilot over the four non-capacity-control variants with seeds 0, 1, and 2. The primary comparison is `full_csgnn_geodesic_cc` versus `hop_gine_geodesic`; lower MAE is better. Test is descriptive only.

## 13. Pruning specificity

Stage 2 runs only if Stage 1 passes and compares no cycle witness, chordless-cycle witness, all simple cycles up to the same R, cycle basis, minimum cycle basis, random count-matched witnesses, shuffled incidence, and length-bin ablation.

## 14. Statistical policy

Pilots use three seeds for directional decisions only and make no significance claim. Final claims require at least 10 predefined seeds or paired folds, a preselected paired test, effect size, confidence interval, and untouched test data until final selection.

## 15. Efficiency accounting

Every main variant must report structural preprocessing, training, inference, and amortized costs separately. Training-only time must not be described as total cost.

## 16. Molecular case studies

Future visualizations must include naphthalene, a fused bicyclic example such as decalin, and 3-5 BACE or BBBP examples. Captions must state: "No molecular bond is removed; only redundant higher-order witnesses are excluded."

## 17. ICML review response map

The lock maps review concerns to design responses: edge preservation, paired internal statistics, modern baseline plan, no LSTM in the main model, explicit cost accounting, scaling gates, and machine-readable implementation symbols.

## 18. Prohibited claims

The lock prohibits claims that chordless paths alone strictly surpass k-hop GNNs, are universally stronger than 3-WL, are a minimal sufficient topological basis, make every chord uninformative, benefit all graph domains, or that predictive SOTA validates a theorem.

## 19. Implementation gates

D.11A completes the semantic, theory, topology, path, cycle-witness, and experiment-design locks. Implementation, deterministic experiments, coverage-cost selection, and neural training approval remain false.

## 20. Next phase: D.11B Structural Compiler V4

D.11B may begin only after this lock is committed. It should implement the new structural compiler under the contracts here, without changing the D.11A evidence or historical runtime outputs.
