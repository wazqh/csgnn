# MolHIV Pilot Seeds 0/1/2 Approval

This document records the Phase D.10A approval for one exact MolHIV pilot matrix. It does not approve final seeds, general GPU execution, cache rebuilding, or paper reproduction.

## Seed-0 Acceptance

The prerequisite seed-0 Recovery2 evidence is accepted as integration-health evidence only:

- Final acceptance audit: `results/molhiv/integration_v3_seed0_recovery2_postprocessed_v2/final_acceptance_audit_v2.json`
- Idempotence evidence: `results/molhiv/integration_v3_seed0_recovery2_postprocessed_v2/postprocessor_generation_evidence_v2.json`
- Immutable execution bundle digest: `f4fa2be912b15c31d563da96c0bcf8da1476c05ec1ac6b70ca16317989a441be`
- Semantic v2 bundle digest: `23c57da36940c18edba2d521eb5c1d7ec171ab20710ddb6080c4d4beeabc7ebe`

The seed-0 ROC-AUC values are not used to choose pilot settings. The seed-0 checkpoints and result rows are not reusable in the pilot.

## Exact Matrix

Approved study and comparison group: `molhiv_pilot_v3_seeds012`

Protocol: `pilot_v3`

Variants:

- `base`
- `corrected_full_cem_K3_R6`
- `reconstruction_gine_cc_lenbin_R11`

Seeds: `0`, `1`, `2`

Expected observations: `9`

All nine observations must be new pilot runs under `results/molhiv/pilot_v3_seeds012/`.

## Locked Training Settings

The full-training profile is frozen in `configs/molhiv_pilot_seeds012_approval.yaml` from `configs/molhiv_settings_lock.yaml` and the current runner contract:

- GINE hidden dimension `64`, layers `3`, dropout `0.0`, batch size `32`
- Adam, learning rate `0.001`, weight decay `0.0`
- No scheduler, no warmup, no gradient clipping, no class weighting
- `BCEWithLogitsLoss`
- Maximum epochs `50`, early-stopping patience `10`, checkpoint every epoch plus validation-best checkpointing
- Float32, AMP disabled, deterministic seed policy plus `CUBLAS_WORKSPACE_CONFIG=:4096:8`
- Global mean pooling with AtomEncoder and BondEncoder enabled

All variants and seeds share every non-treatment setting.

## Decision Policy

Primary comparison: `corrected_full_cem_K3_R6` vs `base`

Secondary exploratory comparison: `reconstruction_gine_cc_lenbin_R11` vs `base`

Pilot decisions are validation-only. Test values are descriptive and cannot change Go/No-Go status.

For each treatment, compute matched-seed validation deltas over seeds `0`, `1`, and `2`, with Student-t 95% intervals marked as small-sample. Do not require significance at `n=3`.

Proceed candidate requires complete paired validation observations, positive mean validation delta, at least two positive seeds, and no correctness, cache, completion, or inactive-parameter blocker.

Hold for review covers positive mean with fewer than two positive seeds, unusually large variance after complete provenance, or efficiency cost concerns.

Stop candidate covers non-positive mean validation delta, at least two negative seeds, or any blocker that invalidates the comparison.

## GPU And Cache Policy

Execution is pinned to physical GPU `1` exposed as logical `cuda:0` with `CUDA_VISIBLE_DEVICES=1`. Automatic GPU selection, GPU fallback, and CPU fallback are disabled.

The two V3 full caches must validate as complete before execution:

- Corrected K3/R6 digest: `fea4abeb95de79d657280cf81a0277f262a5aae8f869a7404cd33098f732a5a8`
- Reconstruction R11 digest: `70a7fbccd263eb8c825e53f491ebc432740c7868fd7fee0d43f11b812ea97929`

The pilot does not modify or rebuild caches.

## Completion And Outputs

Canonical roots:

- Results: `results/molhiv/pilot_v3_seeds012/`
- Logs: `logs/molhiv/pilot_v3_seeds012/`
- Checkpoints: `results/molhiv/pilot_v3_seeds012/checkpoints/`
- Learning curves: `results/molhiv/learning_curves/pilot_v3_seeds012_learning_curves.csv`

Expected output contracts:

- Runs: 9 rows
- Summary: 3 exact-config rows
- Paired effects: 2 validation aggregate treatment-vs-base rows
- Seed diagnostics: 6 treatment-vs-base paired seed rows

Completion is resumable only under the same source/config identity. Completed-run skipping is scoped to the pilot root; skipped completed runs add zero GPU cost, and skip invocation count is tracked separately from skipped-run count. Test finalization remains fail-closed and exactly once after validation-best restore.

Pilot outputs remain excluded from final paper evidence and performance claims. Final seeds require a separate D.10C gate.
