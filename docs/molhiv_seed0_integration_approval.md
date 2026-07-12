# MolHIV Seed-0 Integration Approval

## Scope

This approval is scoped to `study_id=molhiv_seed0_integration_v3` and `comparison_group_id=molhiv_seed0_integration_v3` under `protocol=integration_v3`.

It approves exactly one seed-0, one-epoch integration matrix. It does not approve pilot runs, final seeds, general GPU training, hyperparameter tuning, cache construction, or paper reproduction claims.

## Semantic Safety

Integration is now semantically safe because the corrected K3/R6 route and the explicit R11 reconstruction route have complete full V3 caches, strict write-free validation, and a CC payload audit showing:

- `cache_rebuild_required=false`
- `seed0_integration_semantically_safe=true`
- `model_semantics_mismatch=false`
- no serialized CC support-edge payload

The legacy field `num_cc_memberships` is treated only as a deprecated alias for `num_directed_cycle_co_membership_pair_occurrences`. Models consume CC node features, not serialized CC support edges.

## Exact Matrix

The approved matrix has three runs:

- `base`, seed `0`
- `corrected_full_cem_K3_R6`, seed `0`
- `reconstruction_gine_cc_lenbin_R11`, seed `0`

All three runs use official OGB `ogbg-molhiv` splits, split sizes `32901 / 4113 / 4113`, the official OGB evaluator, GINE, hidden dimension `64`, `3` GINE layers, dropout `0.0`, batch size `32`, Adam, learning rate `0.001`, weight decay `0.0`, no scheduler, no gradient clipping, BCE-with-logits loss, no class weighting, deterministic `set_seed`, float32 precision, AMP disabled, `global_mean_pool`, `AtomEncoder`, and `BondEncoder`.

The one-epoch budget is for integration validation only. The locked early-stopping patience remains `10`, but it cannot extend the one-epoch limit.

## Cache Prerequisites

Corrected K3/R6 cache:

- preprocessing ID: `bfs_exact_hops_2_3__cc_len3_6_binary_logcount`
- config hash: `bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c`
- artifact count: `41127`
- root digest: `fea4abeb95de79d657280cf81a0277f262a5aae8f869a7404cd33098f732a5a8`

R11 reconstruction cache:

- preprocessing ID: `path_none__cc_len4_11_binary`
- config hash: `e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17`
- artifact count: `41127`
- root digest: `70a7fbccd263eb8c825e53f491ebc432740c7868fd7fee0d43f11b812ea97929`

Execution must pass `--require_complete_cache`. It must never pass `--precompute_cache_only` or `--allow_bounded_cache_build`.

## Execution Policy

The enabled shell mode is:

```bash
bash scripts/run_phase_d_molhiv_gpu.sh integration-seed0-v3
```

This original mode is now preserved as a superseded failed partial attempt and exits with code `3`. The isolated recovery mode is:

```bash
bash scripts/run_phase_d_molhiv_gpu.sh integration-seed0-v3-recovery1
```

Actual execution requires CUDA and refuses CPU fallback. Before dataset/model construction, the mode validates this approval, validates the cache prerequisites, requires a clean tracked worktree, and prints source identity.

D.9A.1 adds a separate execution-device amendment in `configs/molhiv_seed0_gpu_execution_amendment.yaml`. Under that amendment, the same `integration-seed0-v3` matrix is approved for physical GPU 1 only, exposed to Python as logical `cuda:0` by `CUDA_VISIBLE_DEVICES=1`. The scientific matrix and all training/cache/result settings remain unchanged.

The recovery `--preflight-only` path validates approvals and caches and constructs the canonical identities for all three variants without requiring CUDA, loading the dataset, constructing models, writing checkpoints/results, or training.

## Labels and Isolation

The corrected run is labeled `corrected_current_evaluation` and is not a paper reproduction.

The R11 run is labeled `explicit_nonexact_reconstruction`, with `not_exact_reproduction=true` and `paper_reproduction=false`.

Outputs are isolated under:

- failed attempt results: `results/molhiv/integration_v3_seed0/`
- recovery results: `results/molhiv/integration_v3_seed0_recovery1/`
- recovery logs: `logs/molhiv/integration_v3_seed0_recovery1/`
- recovery checkpoints: `results/molhiv/integration_v3_seed0_recovery1/checkpoints/`
- recovery learning curves: `results/molhiv/learning_curves/integration_v3_seed0_recovery1_learning_curves.csv`

Rows must carry `integration_only=true`, `exclude_from_final_summary=true`, `exclude_from_performance_claims=true`, `decision_allowed=false`, `decision_status=not_applicable`, `test_descriptive_only=true`, and `test_used_for_configuration_selection=false`.

Any integration summary is diagnostic only. It must keep `small_sample_warning=true` for `n=1` and must not make statistical, Go/No-Go, final-summary, or historical 82.22 comparisons.

## Cost Policy

The planned study record is `molhiv_seed0_integration_v3`, with planned runs `3`, planned seeds `[0]`, and planned max epochs `1`.

This approval task creates no actual GPU cost records. At execution time, completed runs write `run_actual`, all three completed runs write `study_actual`, and `--skip_completed` contributes zero GPU cost.

## Next Step

D.9B will execute the integration manually after this approval commit. This document does not authorize automatic execution.
