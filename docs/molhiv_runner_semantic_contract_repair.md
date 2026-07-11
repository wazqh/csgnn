# MolHIV Runner Semantic-Contract Repair

## 1. Scope and branch lineage

Branch: `fix/molhiv-runner-semantic-contracts`.

Lineage:

- `e355866` Correct MolHIV CEM channel semantics and add paper-faithful reconstruction
- `ccd665e` Enforce MolHIV variant execution contracts
- `74f5eb6` Fix zero-support path updates and parameter accounting
- `9d8515f` Separate MolHIV cache construction from training
- `7afacbc` Harden MolHIV checkpoint and completion identity
- `3b3a2e4` Isolate MolHIV summaries by exact study configuration
- current Task-6 commit placeholder: Complete MolHIV runner semantic-contract repair

## 2. Original failure modes

- Generic registry names could silently map to wrong MolHIV tensors.
- Historical PathMask included a double hop-1 update.
- Empty-hop updates could leak constants into unsupported nodes.
- Unused or inactive parameters were ambiguous because activity was not measured from real gradients.
- V2 and V3 cache identities were ambiguous across semantics and aliases.
- Full structural training could implicitly build caches.
- Stale checkpoints could resume across incompatible code or run identities.
- `--skip_completed` did not guarantee true pre-execution skipping.
- Final test recovery was ambiguous after partial completion.
- Summaries used coarse grouping and could mix incompatible runs.
- Paired test deltas were available by default.
- Planned cost rows could destructively overwrite completed cost evidence.

## 3. Repair boundaries

- Historical current implementation: preserved as provenance only, with explicit historical and double-hop metadata.
- Corrected current implementation: `corrected_full_cem_K3_R6`, using hop 2..K PathMask and exact zero updates.
- Explicit non-exact reconstruction: `reconstruction_gine_cc_lenbin_R11`, using GINE plus binary length bins 4..11.
- Underdetermined legacy paper model: not executable until settings are locked from source evidence.

## 4. Enabled executable contracts

The MolHIV runner resolves only explicit `MolHIVVariantContract` objects. Enabled contracts include current GINE controls, historical audit contracts, corrected contracts, and the explicit non-exact reconstruction. Generic `VARIANT_REGISTRY` entries are not executable MolHIV contracts by themselves.

## 5. Rejected variant names

Rejected names include `legacy_csgnn_original`, CP-named PathMask or Full-CEM variants, unsupported cycle feature controls, LSTM/residual variants, `paperlike_csgnn_without_cs`, `paperlike_gin_cc_R11`, and unresolved R11 corrected labels. Rejections raise before dataset loading and refuse silent backend fallback.

## 6. Shell modes

Historical and misleading shell labels fail closed, including `legacy-smoke`, old parity modes, old route-specific integration labels, old pilot/convergence modes, and historical V2 cache builders. The corrected/reconstruction full-cache V3 labels are enabled only as CPU cache-build-only modes after approval validation.

D.9A adds one scoped enabled performance mode: `integration-seed0-v3`. It is limited to the exact three-run seed-0 matrix in `configs/molhiv_seed0_integration_approval.yaml`, requires complete V3 caches, requires CUDA at execution time, refuses CPU fallback, and writes only to `results/molhiv/integration_v3_seed0/` and `logs/molhiv/integration_v3_seed0/`. Route-specific corrected/reconstruction integration placeholders, pilot modes, and final modes remain disabled.

## 7. V3 cache lifecycle

V3 cache identity is semantic and alias independent. Bounded smoke builds are CPU-only, `cache_scope=bounded_smoke`, `cache_limit_graphs=32`, and isolated under smoke roots. Full-dataset V3 cache construction is approved only for the two exact routes in `configs/molhiv_full_cache_build_approval.yaml`; completion is not claimed until the full cache exists and strict validation passes. Full-dataset structural training requires a complete prebuilt cache and cannot build on miss.

## 7a. CC count metadata semantics

D.8C repairs terminology and accounting for CC counts without changing model behavior or cache identity. See `docs/molhiv_cc_metadata_semantics.md` for the focused specification.

The precise V3 fields are:

- `num_raw_cycle_node_incidences`: `sum(len(c) for c in C)`.
- `num_unique_node_length_memberships`: nonzero entries in the binary node-by-cycle-length feature matrix.
- `num_directed_cycle_co_membership_pair_occurrences`: `sum(len(c) * (len(c) - 1) for c in C)`.
- `num_serialized_cc_support_edges`: serialized CC support edges, currently `0` for node-feature-only V3 caches.

The legacy manifest field `num_cc_memberships` is normalized as a deprecated alias for directed cycle co-membership pair occurrences. It is not used for raw incidence claims, model input size, support-edge accounting, or efficiency claims. If a future manifest includes both legacy and precise fields, they must agree.

Current MolHIV V3 artifacts contain `payload.cc_features` and no CC edge payload. The model path consumes `cc_features -> Data.ccfeat -> Batch.ccfeat -> MolHIVGINE.forward -> NormalizedCCFeatAdapter.forward`, so metadata renaming does not affect predictions. Cache schema version 3, preprocessing version `molhiv_cem_v3_semantic_cache`, artifact format, cache roots, and config hashes remain unchanged.

Validation reports legacy full-cache raw/unique values from D.8C-1 audit provenance when the existing manifest did not record them; it does not write those values into cache roots. Corrected K3/R6 normalizes to raw `706685`, unique `650730`, directed pairs `3369960`, serialized CC support edges `0`. Reconstruction R11 normalizes to raw `748057`, unique `683569`, directed pairs `3686890`, serialized CC support edges `0`.

## 8. Checkpoint/run/completion identity

Checkpoints require strict code, config, protocol, and run identity. Historical schema-less checkpoints are rejected. `completion.json` and `finalization.json` enforce fail-closed recovery, and final test evaluation is exactly once after validation-best restoration.

## 9. Summary/treatment-effect identity

Summaries and paired effects are isolated by exact study/configuration identity, including protocol, run identity, implementation identity, structural identity, and preprocessing identity. Validation and test effects are stored separately.

## 10. Validation-only decision policy

Configuration decisions are validation-only. Test metrics are descriptive after the validation-selected checkpoint is restored and are not used for selection.

## 11. Current allowed operations

- Semantic contract dry-run.
- Mode description.
- Bounded CPU V3 preprocessing smoke.
- Bounded CPU V3 validation smoke.
- Approved CPU-only full V3 cache construction for the corrected K3/R6 route.
- Approved CPU-only full V3 cache construction for the non-exact reconstruction R11 route.
- Read-only full V3 cache validation for those exact routes.
- Scoped seed-0 GPU integration through `integration-seed0-v3` only, after approval validation and manual D.9B execution.
- Unit tests and audits.

## 12. Current prohibited operations

- GPU training outside the scoped seed-0 integration mode.
- Route-specific seed-0 performance integration placeholders.
- Three-seed pilots.
- Final seeds.
- Exact reproduction claims.

## 13. Remaining settings-lock questions

- Literal GIN/GINE.
- `Feature_i` semantics.
- `k=11` semantics.
- Path-channel use.
- Split.
- Batch size.
- Hidden dimension and dropout.
- LSTM/skeleton.
- Optimizer and learning rate.
- Checkpoint/test selection.
- Meaning and provenance of 82.22.

## 14. Next phase

The next phase is MolHIV Settings Lock, not GPU execution.
