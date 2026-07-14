# CSGNN ZINC Pilot Protocol V1

## 1. Scope
D.11G implements and locks the ZINC-12K K4/R6 three-seed pilot protocol. It permits bounded CPU smoke only in D.11G-A and approves the exact D.11H twelve-run GPU pilot only after D.11G-B approval.

## 2. Upstream accepted evidence
The protocol depends on `results/csgnn/zinc_coverage_cost_v1/accepted_v2/` and `configs/csgnn_zinc_v4_cache_acceptance_v2.yaml`. The accepted cache root digest is `d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47`.

## 3. Structural experiment narrative
Base GINE retains original molecular bonds. CSGNN-P adds path structure, CSGNN-C adds cycle structure, and CSGNN-Full combines path structure and cycle structure.

## 4. Four pilot variants
The exact pilot variants are `base_gine`, `hop_gine_geodesic`, `cc_witness_gine`, and `full_csgnn_geodesic_cc`.

## 5. Why Full versus CSGNN-P is primary
The primary question is whether cycle structure adds predictive utility on top of the path-structure backbone, so the primary paired comparison is CSGNN-Full minus CSGNN-P validation MAE.

## 6. Task-label boundary
D.11F feature and structure adapters remain label-free. Targets are read only through `ZINCTaskTargetV1` in `codes/csgnn/zinc_task_adapter_v1.py`.

## 7. Shared model and head
All variants share the ZINC categorical encoders, the base GINE modules, graph readout semantics, and one `64 -> 64 -> 1` regression head.

## 8. Paired initialization
For each seed, common modules are copied into all variants and hashed before training. Variant-specific modules use deterministic derived initialization.

## 9. Fixed training profile
The profile is hidden dimension 64, four layers, K=4, R=6, dropout 0, sum readout, Adam lr 0.001, weight decay 0, batch size 128, max epochs 300, patience 50, L1 loss, no scheduler, no AMP, no target normalization.

## 10. Validation-only selection
The best checkpoint is selected only by complete validation split MAE.

## 11. Test-once descriptive policy
The test split is evaluated once per completed run after best-checkpoint selection. Test metrics are descriptive only.

## 12. Checkpoint and resume
Checkpoints include run, model, training, comparison, dataset, cache, structural, epoch, optimizer, model, and RNG state. Resume requires exact semantic identity equality.

## 13. Run identities
Model identity, training identity, run identity, and comparison invariant hash are recorded. The comparison invariant excludes the variant and includes the seed.

## 14. Result schema
Each run writes `run_config.json`, `identity_manifest.json`, `initialization_manifest.json`, `epoch_history.csv`, `best_checkpoint_manifest.json`, `test_result.json`, `cost_report.json`, `run_file_inventory.json`, and `run_completion.json`.

## 15. Paired pilot statistics
Postprocessing computes paired seed deltas and aggregate mean, standard deviation, standard error, and small-sample t interval without confirmatory p-values.

## 16. Pilot decision rule
Proceed only if all twelve runs are `ok`, Full beats CSGNN-P on mean validation delta, at least two of three paired validation deltas favor Full, and no contract/resource/cache/nonfinite failure is recorded.

## 17. Interpretation matrix
The interpretations for Full beating P, C beating Base without Full beating P, P beating Base alone, and all structural variants failing are fixed before seeing results.

## 18. Cost accounting
Run-level costs are recorded separately from the accepted cache build cost. Cache build wall time is amortized across runs.

## 19. CPU smoke
D.11G-A CPU smoke uses 32 train graphs, 16 validation graphs, one epoch, batch size 16, at most two train batches, and no test metric. It is nonpilot evidence.

## 20. Exact GPU approval boundary
The launch script is disabled until `configs/csgnn_zinc_pilot_approval_v1.yaml` validates. It maps physical GPU 1 to logical `cuda:0`.

## 21. Claim boundaries
No SOTA, significance, universal superiority, exact reproduction, or test-derived pilot decision claim is allowed.

## 22. Next phase: D.11H execution
D.11H may execute only the approved twelve-run matrix. D.11G does not execute the real pilot.
