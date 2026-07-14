# ZINC pilot production protocol v3

## 1. Why v2 was invalidated

V2 validated checkpoints without restoring training state and its smoke/validator asserted lifecycle gates without behaviorally exercising them. The immutable invalidation record binds the audit and disables v2 execution.

## 2. Audit findings

The audit found unsafe resume, overwrite, early test access, list batching, repeated structure loads, incomplete RNG and completion validation, and malformed-completion crashes.

## 3. Unchanged scientific matrix

V3 retains four variants, seeds 0/1/2, K=4, R=6, and the exact model/training profile. The primary delta is Full validation MAE minus Path validation MAE.

## 4. Existing-run lifecycle

Before any write or data/model construction, exact result/checkpoint/log roots classify as absent, valid completed, resumable partial, non-resumable partial, orphan test, identity mismatch, or corrupt. Plain train accepts only absent; resume accepts only resumable partial. An exact-root lock prevents concurrent ownership.

## 5. Test-data firewall

Test features and targets are not instantiated before validation selection is frozen in `completion_candidate.json`. Global cache integrity validation never reads task targets.

## 6. Structure preload

Train and validation artifacts are loaded once per process and retained in dataset items. Production counts are 10,000 and 1,000. A resumed process preloads once again. Test structures load only after freeze.

## 7. Deterministic DataLoader

Real PyTorch `Dataset` and `DataLoader` objects use an explicit SHA-256-derived per-seed/per-epoch order with `num_workers=0`. Validation and test use fixed order.

## 8. Production training

The shared lifecycle performs global L1 optimization, finite checks, gradient clipping, complete validation, strict best selection, early stopping, and maximum-epoch termination.

## 9. Checkpoint identities

Best and last schema-3 checkpoints bind protocol, model, training, run, comparison, source, dataset, feature, adapter, cache, structural, variant, seed, scope, and test-count identities.

## 10. Native RNG state

Python, NumPy, Torch CPU, and conditional CUDA RNG states are stored in native restorable forms and restored with their native APIs.

## 11. Strict resume

Resume restores model, optimizer, best state, patience, history, next epoch, order hashes, and every RNG stream. Smoke scopes cannot resume production.

## 12. Completion candidate

The candidate freezes best-checkpoint selection and records zero test access/evaluation before test construction.

## 13. Test-once receipt

Test inference runs exactly once from the validated best checkpoint. The receipt binds result and checkpoint hashes and records one invocation.

## 14. Read-only completed reuse

A valid completed run is independently verified and returned without model construction, test access, or file rewrite.

## 15. Run finalization

Config, identities, initialization, history, checkpoints, checkpoint manifest, candidate, test result, receipt, cost, and inventory precede `run_completion.json`.

## 16. Independent completion validation

The validator rereads content and hashes, cross-checks identities/counts/checkpoints/receipt/inventory/mtime, and returns structured failure types.

## 17. Blocked decision states

Missing or partial matrices produce `blocked_incomplete`; malformed or contract-invalid runs produce `blocked_contract_failure` without dereferencing unsafe fields.

## 18. Genuine contract smoke

The behavioral smoke invokes the shared lifecycle, DataLoaders, optimizer, resume, test-once guard, completion validator, read-only reuse, and all postprocessing decisions.

## 19. Real ZINC CPU smoke

The CPU-only bounded smoke uses 32 train and 16 validation graphs, two train batches, one validation batch, the real encoder/model/cache, and no test adapter.

## 20. Exact v3 approval

Approval is issued only from clean post-implementation-commit evidence and binds its raw hashes and all scientific/cache/source identities.

The exact approval is `configs/csgnn_zinc_pilot_approval_v3.yaml`; it authorizes only the twelve-run v3 matrix and no later phase.

## 21. GPU execution boundary

The manual script maps physical GPU 1 to logical `cuda:0`, runs sequentially, and never builds cache, postprocesses, or advances phases. R2 does not execute it.

## 22. Claim boundaries

The three-seed result is directional pilot evidence only: no significance, universal-superiority, SOTA, or exact-paper-reproduction claim.
