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

## 6. Disabled shell modes

Historical and misleading shell labels now fail closed, including `legacy-smoke`, old parity modes, old integration/pilot/convergence modes, and historical V2 cache builders. Future corrected/reconstruction full-cache and performance labels are visible but disabled until settings lock.

## 7. V3 cache lifecycle

V3 cache identity is semantic and alias independent. Bounded smoke builds are CPU-only, `cache_scope=bounded_smoke`, `cache_limit_graphs=32`, and isolated under smoke roots. Full-dataset structural training requires a complete prebuilt cache and cannot build on miss.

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
- Unit tests and audits.

## 12. Current prohibited operations

- Full cache builds.
- GPU training.
- Seed-0 performance integration.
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
