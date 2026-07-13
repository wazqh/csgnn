# CSGNN ZINC Adapter Cache V2

## 1. Scope

D.11F implements the label-free ZINC-12K feature adapter, the K4/R6 V4 structural cache builder, strict cache validation, and tiny CPU no-grad neural integration. It does not approve training.

## 2. Accepted-v2 provenance

The only accepted upstream selection root is `results/csgnn/zinc_coverage_cost_v1/accepted_v2`. Its raw root digest, semantic bundle digest, selected K/R, and selection record SHA are locked in `configs/csgnn_zinc_adapter_cache_v2.yaml`.

## 3. Why the old accepted root is rejected

`results/csgnn/zinc_coverage_cost_v1/accepted_after_provision` is quarantined and is not referenced by the D.11F config, approval, builder, or validator.

## 4. Dataset feature boundary

The adapter may read only `x`, `edge_index`, `edge_attr`, and `num_nodes` from `torch_geometric.datasets.ZINC(root=/data3/qhu/CSGNN/datasets/ZINC, subset=True)`.

## 5. Label firewall

`y`, `target`, `label`, `mae`, `prediction`, and `task_metric` are forbidden. Attempts to route labels through the adapter raise `LabelAccessForbidden`; labels are not serialized or hashed.

## 6. Train-derived categorical schemas

The node and edge vocabularies are derived from train only. Validation and test unseen values map to explicit per-column unknown tokens and never enlarge train vocabularies.

## 7. Node and edge encoders

The adapter uses one embedding table per categorical feature column and sums column embeddings. Initialization is deterministic from an explicit CPU seed.

## 8. Dataset, structural, and collection identities

Dataset source identity includes dataset digest, split counts, and graph order. Structural semantic identity includes only V4 compiler semantics and K4/R6. Collection identity combines dataset identity, structural identity, split identity, and global graph identity policy.

## 9. K4/R6 structural cache

The cache stores structure only: exact hop levels 2, 3, 4 and chordless cycle witnesses of lengths 3 through 6. Hop 1 and serialized cycle-clique support edges are forbidden.

## 10. Atomic root construction

Real builds use a sibling `.building.<uuid>` root and promote it with an atomic rename after all artifacts, split manifests, validation, fsync, and the collection manifest are complete.

## 11. Cache manifests

Each split has a split manifest. The collection manifest records counts, identity, byte accounting, aggregate hop/cycle statistics, creator commit/tree, and collection integrity.

## 12. Strict write-free validation

Validation inventories relative paths, sizes, allocated bytes, mtimes, and SHA-256 before and after validation. Any change fails validation.

## 13. Logical versus allocated storage

The manifest records logical file bytes, allocated disk bytes, artifact container bytes, manifest bytes, actual serialized bytes, and `serialized_to_estimated_payload_ratio`.

## 14. Precise structural statistics

The manifest aggregates hop-2/3/4 support pairs, cycle-3/4/5/6 counts, raw incidences, unique cycle nodes, node-length memberships, cycle-edge occurrences, zero-cycle graphs, and serialized CC support edges.

## 15. Tiny CPU integration

After strict cache validation, eight deterministic graphs are loaded with feature records and V4 artifacts, encoded on CPU, collated, and run through five no-grad core variants.

## 16. Structural presentation names

The paper-facing aliases are Base GINE, CSGNN-P, CSGNN-C, CSGNN-Full, and Parameter-Matched Base.

## 17. Claim boundaries

Cache acceptance is integration evidence only. It is not performance evidence, exact paper reproduction, or pilot approval.

## 18. Unapproved activities

Prediction heads, losses, optimizers, backward passes, CUDA, training loops, evaluation, paper edits, and D.11G pilot execution remain unapproved.

## 19. Next gate

The next gate is D.11G: ZINC three-seed pilot protocol and execution approval.
