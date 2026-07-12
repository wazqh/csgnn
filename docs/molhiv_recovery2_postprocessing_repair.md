# MolHIV Recovery2 Postprocessing Repair

Recovery2 execution completed successfully at execution commit
`b97354d5a85334c1b7c1b978294c280b77746cbc` and tree
`36c66b5491d8ed41ac6216d1136d1ae29c579ebb`. The execution produced exactly
three seed-0 integration runs for `base`, `corrected_full_cem_K3_R6`, and
`reconstruction_gine_cc_lenbin_R11`. Each run completed one epoch, restored the
validation-best checkpoint, evaluated test once, and wrote checkpoint-schema-v2
state.

Execution completeness and postprocessing completeness are different claims.
The original GPU execution is immutable and remains valid as a one-epoch
integration check. The original postprocessing is superseded because the
canonical CSV metadata did not fully preserve all provenance and policy fields.
No retraining is needed: the v2 bundle is derived from completed execution
artifacts, completion/finalization state, checkpoint metadata, original final
run rows, and validated cache audit metadata.

## D.9B-2 Findings

1. `model_identity_hash` was missing from the original runs CSV.
2. Corrected and R11 rows reported `num_raw_cycle_node_incidences=0` and
   `num_unique_node_length_memberships=0` even though validated cache audits
   establish nonzero precise values.
3. Summary rows omitted policy fields including `integration_only` and
   `decision_status`.
4. The original paired-effects CSV mixed seed rows and aggregate rows in the
   canonical output.
5. The original cost manifest recorded `skipped_completed_count=1`; that value
   is preserved as a legacy reported value and is not rewritten into three
   historical skipped runs.

## Immutable Original Policy

Original Recovery2 result CSVs, checkpoints, completion files, logs, caches, and
learning curves are not edited. The repair writes a separate derived bundle:

`results/molhiv/integration_v3_seed0_recovery2_postprocessed_v2/`

The v2 postprocessor verifies the immutable source bundle and fails closed on
conflicting existing v2 outputs. Re-running the postprocessor with identical
inputs produces byte-identical semantic outputs.

Durable D.9B-5 evidence for that byte-identical behavior is recorded separately
in `postprocessor_generation_evidence_v2.json`. The evidence manifest indexes
the nine semantic v2 files by size, SHA-256, row count, duplicate-row count, and
a semantic bundle digest, and is excluded from its own digest.

## V2 Contract

The v2 runs CSV contains exactly three rows. Model identity is recovered from
checkpoint `canonical_training_config["model"]` metadata and written as
`model_identity_hash`. The original completion JSON files did not store a
nonempty top-level model identity field, so the v2 audit records this recovery
source explicitly.

Precise CC metadata comes from validated full-cache audit files:

- Corrected K3/R6: raw cycle-node incidences `706685`, unique node-length
  memberships `650730`, directed pair occurrences `3369960`, serialized CC
  support edges `0`.
- R11 reconstruction: raw cycle-node incidences `748057`, unique node-length
  memberships `683569`, directed pair occurrences `3686890`, serialized CC
  support edges `0`.
- Base: CC count fields are `not_applicable` under the control convention.

The v2 summary CSV contains exactly three rows, one per exact variant
configuration. Recovery2 policy fields are preserved:
`integration_only=true`, `exclude_from_final_summary=true`,
`exclude_from_performance_claims=true`, `decision_allowed=false`,
`decision_status=not_applicable`, `test_descriptive_only=true`,
`test_used_for_configuration_selection=false`, and
`small_sample_warning=true`.

The v2 canonical paired-effects CSV contains exactly two aggregate rows:

- `corrected_full_cem_K3_R6` vs `base`
- `reconstruction_gine_cc_lenbin_R11` vs `base`

Validation paired-effect fields and test descriptive paired-effect fields are
kept in the same aggregate row. Seed-level diagnostics are emitted separately as
`*_paired_effect_seed_diagnostics_v2.csv` and are not additional comparison
observations.

## Skip Accounting

The repair uses separate terms:

- `skip_command_invocation_count`: command invocations that entered
  skip-completed handling.
- `skipped_completed_run_count`: individually validated run identities skipped
  by future execution behavior.
- `posthoc_verified_skippable_run_count`: completion records validated by a
  later read-only scan.
- `additional_gpu_cost_from_skip`: GPU cost caused by skip handling.

For historical Recovery2, the legacy manifest value is preserved as
`legacy_skipped_completed_count=1`. It supports
`skip_command_invocation_count=1`, not a durable claim that three historical
run-skip events occurred. A read-only posthoc completion scan can establish
`posthoc_verified_skippable_run_count=3` with
`count_basis=validated_completion_records` and
`historical_event_reconstruction=false`.

## Pilot Status

The v2 repair makes the completed seed-0 integration bundle internally
auditable. It does not turn one-epoch integration metrics into method evidence.
Pilot execution may be semantically possible after the v2 audit is accepted, but
pilot/final/general GPU training remains unapproved by this repair.
