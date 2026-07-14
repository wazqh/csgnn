# CSGNN ZINC Pilot Result Schema V2

## Identities

`model_identity` records protocol version, feature schema SHA, adapter SHA, variant, hidden dimension, layers, K/R, dropout, readout, gates, and prediction head.

`training_identity` records Adam, learning rate, weight decay, L1 loss, batch size, max epochs, patience, min delta, gradient clipping, scheduler, dtype, AMP disabled, target normalization, workers, pin memory, and split shuffling policy.

`run_identity` records model/training identities, dataset source digest, split counts, accepted cache root digest, cache collection integrity, structural semantic SHA, variant, seed, execution mode, source commit/tree, clean worktree flag, and comparison invariant hash.

`comparison_invariant_hash` is shared by all four variants for one seed and differs across seeds.

## Checkpoints

`best.pt` and `last.pt` use `checkpoint_schema_version=2`. Required fields include protocol, model, training, run, comparison invariant, source commit/tree/clean flag, dataset, feature schema, adapter, cache integrity, cache digest, structural semantic SHA, variant, seed, epoch, model state, optimizer state, best validation MAE, best epoch, patience state, epoch history row count, train order digests, Python RNG, NumPy RNG, torch CPU RNG, optional torch CUDA RNG, and test evaluation count.

## Run Files

Each completed run contains `run_config.json`, `identity_manifest.json`, `initialization_manifest.json`, `epoch_history.csv`, `best_checkpoint_manifest.json`, `test_result.json`, `cost_report.json`, `run_file_inventory.json`, and `run_completion.json`.

`run_completion.json` is written last and is the only file that can mark a run observable.

## Epoch History

Each row records epoch, train and validation graph counts, global train and validation MAE, absolute error sums, learning rate, wall time, CPU RSS, optional GPU memory, train order SHA, gate diagnostics, structural delta diagnostics, and enabled parameter activity status.

## Test Result

`test_result.json` uses `test_result_schema_version=2` and records run identity, best checkpoint SHA, best epoch, best validation MAE, test graph count, test absolute error sum, test MAE, `descriptive_only=true`, `used_for_checkpoint_selection=false`, `used_for_early_stopping=false`, `used_for_pilot_decision=false`, and `test_evaluation_count=1`.

## Decisions

Postprocessing writes `run_observations.csv`, `variant_summary.csv`, `paired_seed_diagnostics.csv`, `paired_aggregate_summary.csv`, `pilot_decision.json`, `pilot_cost_summary.csv`, and `pilot_semantic_manifest.json`.

Decision values are `blocked_incomplete`, `blocked_contract_failure`, `proceed_candidate`, and `stop_candidate`. Only complete `status=ok` runs contribute metrics, and test metrics are descriptive only.
