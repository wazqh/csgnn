# MolHIV Seed-0 Integration Pairing Recovery

Recovery1 (`molhiv_seed0_integration_v3_recovery1`) was launched from commit
`7434df5572894b05157915c1ca951d3d5d487290`. The approval, source identity,
GPU-1 mapping, `CUDA_VISIBLE_DEVICES=1`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`
preflights passed. Base completed. Corrected completed epoch 1, validation,
test, checkpointing, finalization, and completion writing. The process then
failed during study-level paired-effect generation, before reconstruction was
launched.

The exact failure was:

```text
ValueError: MolHIV comparison invariant mismatch:
seed=0 model_family:
treatment='corrected_gine'
control='current_gine'
```

## Defect Class

The defect is classified as:

- `study_result_postprocessing_bug`
- `treatment_axis_contract_bug`
- `comparison_invariant_schema_bug`
- `integration_preflight_coverage_gap`

It is not classified as a model semantics, cache semantics, training,
checkpoint, or determinism environment failure.

## Comparison Contract

For `treatment_axis=variant`, `model_family` is treatment-dependent. Base,
corrected, and reconstruction variants intentionally report different family
or contract labels. The shared scientific backbone remains GINE, with OGB
AtomEncoder/BondEncoder and GINEConv read through the invariant backbone fields.

The repaired comparison contract separates fields into:

- Invariants: study/protocol identity, seed, dataset and split identity,
  evaluator and metric identity, GINE backbone, encoder/readout choices,
  hidden dimension, GINE layer count, dropout, batch size, optimizer,
  learning rate, weight decay, scheduler, clipping, loss, class weighting,
  deterministic settings, CUBLAS policy, precision/AMP, selection metric,
  checkpoint selection split, test policy, integration-only status,
  decision policy, and paper-reproduction status.
- Treatment fields: variant names, canonical variant, contract and
  implementation IDs, `model_family`, structural module presence and placement,
  path and cycle semantics, K/R, CC bins/channels/encoding, cache identity,
  model identity hash, treatment-specific training hash, parameter counts,
  scientific label, and non-exact-reproduction labels.
- Observation fields: run identity, checkpoints, timestamps, wall time, GPU
  memory, physical GPU index, cost fields, and metric observations.

Unknown mismatched comparison fields fail closed. The repair does not globally
disable invariant validation.

## Comparison Hash

Recovery2 rows carry a `comparison_invariant_config` and
`comparison_invariant_hash`. This hash contains only shared scientific,
protocol, and training-policy fields. It excludes structural treatment fields,
cache identities, treatment-specific model identities, and run identities.

Base, corrected, and reconstruction Recovery2 fixtures share the same
`comparison_invariant_hash`. Their `training_config_hash`,
`model_identity_hash`, and `run_identity_hash` remain treatment-specific.

## Recovery1 Disposition

Recovery1 is preserved for provenance and is not reused as a complete study.
Its checkpoints, completion files, run rows, learning curve, logs, and cost
manifest remain untouched. Because run, checkpoint, and completion identities
are source-bound, Recovery2 reruns all three variants under the repaired tree.

The shell mode `integration-seed0-v3-recovery1` is disabled and exits code 3,
stating that the failed partial postprocessing attempt is preserved and
superseded by `integration-seed0-v3-recovery2`.

## Recovery2 Scope

Recovery2 keeps the same matrix, cache roots, training settings, GPU policy,
and determinism policy:

- Variants: `base`, `corrected_full_cem_K3_R6`,
  `reconstruction_gine_cc_lenbin_R11`
- Seed: `0`
- Epochs: `1`
- Physical GPU: `1`
- Logical CUDA: `cuda:0`
- `CUDA_VISIBLE_DEVICES=1`
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`
- Result root: `results/molhiv/integration_v3_seed0_recovery2/`
- Log root: `logs/molhiv/integration_v3_seed0_recovery2/`
- Checkpoint root:
  `results/molhiv/integration_v3_seed0_recovery2/checkpoints/`
- Learning curve:
  `results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv`

Recovery2 remains integration-only and non-decision-bearing. Pilot, final, and
general GPU training approvals remain false. This is not a paper reproduction
claim.
