# CSGNN ZINC Pilot Result Schema V1

## Run Files
`run_config.json` records model, training, and smoke override settings.

`identity_manifest.json` records model identity, training identity, dataset/source identity, cache identity, seed, execution mode, source commit/tree, comparison invariant hash, and run identity hash.

`initialization_manifest.json` records common initialization hash, per-variant common hashes, variant-specific hashes, full-model hashes, and parameter counts.

`epoch_history.csv` records epoch, train and validation graph counts, train MAE, validation MAE, learning rate, wall time, peak memory, gate values, and path/cycle delta diagnostics.

`best_checkpoint_manifest.json` records the best checkpoint path, best validation MAE, and best epoch.

`test_result.json` records descriptive test metadata and `test_evaluation_count`. CPU smoke records no test metric.

`cost_report.json` records run-level cost and marks accepted cache build cost as external.

`run_file_inventory.json` records files present before completion.

`run_completion.json` is written last and records status, scope, variant, seed, validation metric, test policy, cache digests, and parameter activity.

## Checkpoint Fields
Checkpoints contain `checkpoint_schema_version`, `run_identity`, `model_identity`, `training_identity`, `comparison_invariant_hash`, dataset/cache/structural identifiers, variant, seed, epoch, model state, optimizer state, best validation MAE, best epoch, patience state, and Python/NumPy/torch RNG states.

## Postprocessed Files
`run_observations.csv` contains one row per complete `ok` pilot observation.

`variant_summary.csv` contains variant, presentation name, seed count, validation mean/std/stderr/small-sample CI, descriptive test mean/std, best epoch mean, training time mean, peak GPU memory mean, and cache preload time mean.

`paired_seed_diagnostics.csv` contains comparison, left/right variants, seed, validation MAEs, validation delta, descriptive test MAEs, and descriptive test delta.

`paired_aggregate_summary.csv` contains mean delta, std, stderr, small-sample interval, and positive/negative/zero counts.

`pilot_decision.json` records `proceed_candidate`, `stop_candidate`, `blocked_incomplete`, or `blocked_contract_failure` and states that test metrics were not used.

`pilot_cost_summary.csv` or `pilot_cost_summary.json` records run-level and amortized cache costs.

`pilot_semantic_manifest.json` records the postprocessing semantic bundle identity.

## Identity Rules
Run identities are unique across all twelve runs. For a fixed seed, all variants share one comparison invariant hash. Across seeds, comparison invariant hashes differ. Smoke identities use execution mode `cpu_smoke` and cannot resume pilot training.
