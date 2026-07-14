# ZINC pilot result schema v3

Every run is bound by protocol, model, training, run, comparison, implementation commit/tree, dataset-source, feature-schema, adapter, cache-collection, cache-root, and structural-semantic hashes.

`run_config.json` records variant, seed, scope and lifecycle bounds. `identity_manifest.json` contains the canonical run identity. `initialization_manifest.json` records paired initialization hashes. `epoch_history.csv` contains exact graph counts, absolute-error sums, MAEs, deterministic order hashes, optimizer rate, timing/resource telemetry, gate/delta diagnostics, activity, and clipping evidence.

`best.pt` and `last.pt` use checkpoint schema 3. They contain identities, model/optimizer state, epoch and next epoch, best/patience/history state, per-epoch order hashes, native RNG state, zero test evaluations, and mode scope. `best_checkpoint_manifest.json` binds the selected checkpoint raw SHA-256.

`completion_candidate.json` uses candidate schema 3 and records normal termination, reason, best hash/epoch/validation MAE, frozen selection, no test access, zero test evaluations, and unchanged cache.

`test_result.json` uses schema 3 and records run identity, best checkpoint identity, 1,000-graph count in production, absolute error, MAE, descriptive-only status, selection exclusions, and evaluation count one. `test_once_receipt.json` binds its raw hash, best hash, post-candidate access, and exactly one inference invocation.

`cost_report.json` records total and preload telemetry plus preload counts. `run_file_inventory.json` binds every preceding result file and both checkpoints. `run_completion.json`, written last, records `status=ok`, exact counts, validation-only selection, cache/activity/nonfinite gates, and one test evaluation.

Existing-run states are `absent`, `valid_completed`, `partial_resumable`, `partial_nonresumable`, `orphan_test_result`, `identity_mismatch`, and `corrupt`. Independent completion validation returns `valid` or `contract_violation` with structured failure types. Postprocessing returns `blocked_incomplete`, `blocked_contract_failure`, `proceed_candidate`, or `stop_candidate`.
