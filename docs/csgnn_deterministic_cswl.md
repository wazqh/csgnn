# Deterministic CS-WL Experiments

## 1. Scope

D.11C implements CPU-only deterministic color refinement over synthetic graph families. It does not build neural models, train predictors, invoke CUDA, load molecular datasets, or write real cache roots.

## 2. Relation to corrected theorem

The corrected theory treats shortest chordless-geodesic strata as ordinary shortest-path hop strata. Any strict refinement must come from the explicitly specified chordless-cycle witness incidence encoding.

## 3. Exact color-refinement engine

The engine uses immutable tuple signatures and exact discrete equality. SHA-256 is used only for reporting and file integrity, not for deciding color equality.

## 4. Global color vocabulary

Each refinement round interns signatures jointly across the complete graph collection. Unique signatures are sorted deterministically and assigned consecutive integer colors.

## 5. Historical flat-CP method

`historical_flat_cp_literal` aggregates the union of exact-hop levels up to K without hop labels and without a separate original-edge message. It is an audit-only negative method.

## 6. Shortest-path k-hop method

`shortest_path_khop` uses an independent shortest-distance computation and preserves hop positions in the node update.

## 7. Stratified CP method

`stratified_cp` uses adjacency at hop 1 and V4-style exact-hop payloads for hops 2..K. Its partition is required to equal `shortest_path_khop` round by round.

## 8. CC-length encoding

`cc_length_static` combines one-WL neighbor colors with static incident chordless-cycle lengths. It discards individual cycle identity.

## 9. CC-witness incidence encoding

`cc_witness_incidence` constructs cycle-token colors from cycle length, the multiset of node colors on each cycle, and constant unlabeled edge tokens with preserved multiplicity. Nodes aggregate incident cycle-token colors.

## 10. Full CS-WL

`full_stratified_cp_cc_witness` combines the complete stratified hop signature with incident cycle-token multisets, so it must refine or equal shortest-path k-hop.

## 11. P4/K1,3 counterexample

The runner generates P4 and K1,3 internally with uniform initial colors and K=3. Flat CP must collapse them, while shortest-path k-hop and stratified CP must separate them.

## 12. Small-graph equivalence verification

The small-graph check covers all simple graphs for n<=5 plus a deterministic n=6 sample. It verifies shortest-path/stratified equivalence, Full-refines-Hop, and relabeling invariance.

## 13. Graph8c results

When the source audit passes, Graph8c runs over the repository graph6 source and reports method summaries, collision groups, and witness statistics for the configured K/R sweep.

## 14. EXP results

When the validated EXP source is present and complete, EXP uses consecutive designated pairs. Graph labels are ignored in the deterministic signatures.

## 15. SR results

The repository SR source is audited from graph6. Dense cycle enumeration is budgeted fail-closed, with any budget event recorded separately from semantic summaries.

## 16. Shrikhande/rook encoding audit

Shrikhande and 4x4 rook graphs are generated internally and checked for parameters n=16, degree=6, lambda=2, mu=2. Separation is measured, not assumed.

## 17. Refinement relations

The audit records exact partition equality for shortest-path versus stratified CP, Full-refines-Hop, and the measured relation between CC-witness and CC-length.

## 18. Strictness evidence and exact scope

Strictness is recorded only for an exact non-isomorphic graph pair where Hop collides and Full or witness incidence separates. No universal claim is emitted.

## 19. Cycle-witness adequacy decision

The gate derives `adequate`, `partially_adequate`, `not_adequate`, or `inconclusive` from deterministic separation evidence and correctness checks.

## 20. Runtime and witness statistics

Runtime and RSS are telemetry and excluded from semantic bundle hashes. Witness counts and incidence counts are semantic summaries.

## 21. Reproducibility

The required workflow runs two independent executions and validates byte-identical semantic bundles before creating an accepted root.

## 22. Claim boundaries

D.11C does not claim superiority over 3-WL, KPGNN, or all graph families. Neural performance cannot validate the theorem.

## 23. Next gate

D.11D remains blocked unless deterministic experiments complete and the cycle-witness status is adequate or explicitly approved as partial.
