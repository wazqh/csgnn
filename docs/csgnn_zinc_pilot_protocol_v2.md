# CSGNN ZINC Pilot Protocol V2

## 1. Why v1 was invalidated

The v1 approval remains historical evidence only. Its production `--train` path validated approval and exited before full training, best/last checkpointing, test-once evaluation, and final run completion.

## 2. Audit findings

The D.11G audit status was `repair_required`. The primary blocker was incomplete production training in `codes/experiments/run_zinc_pilot_v1.py`; the secondary blocker was missing `blocked_incomplete` and `blocked_contract_failure` postprocessing states.

## 3. V2 scientific protocol

V2 keeps the same scientific experiment: ZINC-12K, K=4, R=6, hidden dimension 64, four GINE/CSGNN variants, seeds 0/1/2, validation-only checkpoint selection, and descriptive test metrics.

## 4. Unchanged experiment matrix

The exact variants are Base GINE, CSGNN-P, CSGNN-C, and CSGNN-Full. The exact matrix has 12 runs.

## 5. Production training lifecycle

The v2 runner implements complete train and validation loops, finite-loss and finite-gradient checks, gradient clipping, optimizer steps, best/last checkpoint writes, best-checkpoint reload, one descriptive test evaluation, and completion written last.

## 6. Deterministic data ordering

Each epoch derives a deterministic train order from seed and epoch. All variants for the same seed share the same order digest.

## 7. Validation-only checkpoint selection

Best checkpoint replacement uses strictly lower validation MAE. Ties do not replace the best checkpoint. Test metrics are unavailable during checkpoint selection.

## 8. Best/last checkpoints

`last.pt` is written every epoch. `best.pt` is updated only on validation improvement. Both use schema version 2 and atomic replace with parent-directory fsync.

## 9. Strict resume

Resume is allowed only from compatible `last.pt`, with exact protocol, model, training, run, comparison, source, dataset, adapter, and cache identities. Completed runs and smoke checkpoints are rejected.

## 10. Test-once semantics

After training, v2 validates `best.pt`, loads it once, evaluates the full test split once, writes `test_result.json`, and finalizes `run_completion.json`. A valid completed run is reused read-only.

## 11. Run-directory lifecycle

The write order is run config, identities, initialization, epoch/checkpoint outputs, best checkpoint manifest, test result, cost report, run file inventory, then run completion.

## 12. Completion statuses

Allowed statuses are `ok`, `failed`, `interrupted`, `identity_mismatch`, `cache_mismatch`, `nonfinite`, and `contract_violation`. Only `ok` enters postprocessing.

## 13. Blocked postprocessing states

Incomplete matrices return `blocked_incomplete`. Invalid run contracts return `blocked_contract_failure`. Neither state fabricates observations.

## 14. CPU smoke

The CPU smoke uses real bounded ZINC data: train 32, validation 16, one epoch, two train batches, one validation batch, all four variants, no test labels, no CUDA, and no pilot observation.

## 15. Production contract smoke

The contract smoke uses synthetic fixtures to exercise the production lifecycle, best/last checkpoints, best reload, test-once guard, finalization, and blocked postprocessing states without using real test labels.

## 16. Exact v2 approval

The v2 approval must bind the implementation commit/tree, protocol hash, accepted cache digest, CPU smoke evidence, contract smoke evidence, exact roots, exact matrix, and GPU1 mapping.

## 17. GPU1 execution boundary

The D.11H launch script sets `CUDA_VISIBLE_DEVICES=1` and uses logical `cuda:0`. There is no GPU0, `cuda:1`, CPU fallback, cache build, parallel execution, automatic postprocessing, or next phase.

## 18. Claim boundaries

The pilot can support only a bounded predictive-utility decision. It does not approve SOTA, significance, universal superiority, final seed execution, pruning specificity, or exact paper reproduction claims.

## 19. Next phase

D.11H may execute only the exact approved v2 matrix after v2 approval validation. This repair phase does not execute D.11H.
