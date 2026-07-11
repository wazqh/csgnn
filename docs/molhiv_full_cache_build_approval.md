# MolHIV Full V3 Cache Build Approval

## Scope

Phase D.8B-1 approves full-dataset V3 cache construction only. It does not approve training, validation/test evaluator execution, checkpoint creation, seed-0 integration, pilot runs, final runs, CUDA use, or paper reproduction claims.

The committed approval file is:

- `configs/molhiv_full_cache_build_approval.yaml`

The approval validator is:

- `codes/scripts/validate_molhiv_full_cache_approval.py`

## Bounded-Smoke Evidence

The approval is bounded by:

- audit: `results/molhiv/settings_lock/molhiv_bounded_cache_smoke_audit.json`
- audit SHA-256: `00579fc9e2252d41ce7bdb32f897c0e1e68560dbbb3d2f75ac3f3cb660d29323`
- settings-lock commit: `1dfe5d4`
- settings-lock tree: `530b3d01b4873f7b7dcec9a4e770d32210d1a282`

The bounded-smoke audit passed for both routes. It validated cache schema 3, source graph digests, 32 artifacts per route, no missing/extra/duplicate/corrupt/zero-byte artifacts, write-free validation, bounded-scope rejection for full-dataset use, no V2 cache modification, and no CUDA/training/evaluator/checkpoint use.

## Approved Routes

Exactly two full-dataset cache routes are approved.

Route `corrected_current_k3r6_v3`:

- variant: `corrected_full_cem_K3_R6`
- scientific label: `corrected_current_evaluation`
- preprocessing ID: `bfs_exact_hops_2_3__cc_len3_6_binary_logcount`
- cache schema: 3
- cache scope: `full_dataset`
- dataset: `ogbg-molhiv`
- expected graph count: 41127
- PathMask hops: `[2, 3]`
- CC bins: `[3, 4, 5, 6]`
- CC channels: `[binary, log1p_count]`
- device: CPU
- training allowed: false

Route `reconstruction_gine_cc_r11_v3`:

- variant: `reconstruction_gine_cc_lenbin_R11`
- scientific label: `explicit_nonexact_reconstruction`
- preprocessing ID: `path_none__cc_len4_11_binary`
- cache schema: 3
- cache scope: `full_dataset`
- dataset: `ogbg-molhiv`
- expected graph count: 41127
- PathMask: disabled
- CC bins: `[4, 5, 6, 7, 8, 9, 10, 11]`
- CC channels: `[binary]`
- non-exact reconstruction: true
- device: CPU
- training allowed: false

## Policy

This is cache-build-only approval because the bounded smoke validates preprocessing semantics and cache mechanics, not model performance. The corrected route may be used for corrected-current CEM evaluation after a complete full cache exists. The reconstruction route remains an explicit non-exact reconstruction. The historical 82.22 result remains unreproduced and exact paper reproduction is not approved.

The cache identity is semantic. Timestamps, result paths, and runtime labels are not part of the semantic cache identity.

## CC Count Metadata

D.8C clarifies count metadata terminology without rebuilding or mutating the existing V3 caches. The focused specification is `docs/molhiv_cc_metadata_semantics.md`.

There are three distinct CC quantities:

- `num_raw_cycle_node_incidences`: `sum(len(c) for c in C)`.
- `num_unique_node_length_memberships`: nonzero count in the binary node-by-cycle-length feature matrix.
- `num_directed_cycle_co_membership_pair_occurrences`: `sum(len(c) * (len(c) - 1) for c in C)`.

Existing full V3 manifests retain the legacy field `num_cc_memberships`. That field is a deprecated alias for `num_directed_cycle_co_membership_pair_occurrences`, not a raw incidence count and not a serialized edge count. Future manifests write the precise fields, `num_serialized_cc_support_edges=0`, and `cc_count_metadata_semantics_version=2`.

The current V3 artifacts serialize node-level `cc_features` only. They contain no CC support-edge payload, and the model consumes `Data.ccfeat`, not CC edge tensors. Therefore predictions, preprocessing tensors, cache schema version 3, preprocessing version `molhiv_cem_v3_semantic_cache`, cache roots, and config hashes are unchanged. No cache rebuild is required for this metadata fix.

D.8C-1 normalized full-cache values are:

- corrected K3/R6: raw incidences `706685`, unique node-length memberships `650730`, directed co-membership pair occurrences `3369960`, serialized CC support edges `0`.
- reconstruction R11: raw incidences `748057`, unique node-length memberships `683569`, directed co-membership pair occurrences `3686890`, serialized CC support edges `0`.

Semantic safety does not approve execution. `seed0_integration_semantically_safe=true`, but `seed0_integration_approved=false` and `gpu_training_ready=false`.

## Storage Preflight

Before a full cache build, the shell runner validates the approval and prints:

- route ID and preprocessing ID
- resolved canonical config hash
- target cache root
- expected graph count
- device
- Git commit/tree and worktree status
- filesystem free bytes
- bounded-smoke-derived estimated cache bytes
- required free bytes
- active builder-lock status

The estimate is derived from the matching 32-graph bounded smoke:

```text
estimated_cache_bytes = bounded_cache_content_bytes / 32 * 41127
required_free_bytes = max(3 * estimated_cache_bytes, estimated_cache_bytes + 2 GiB)
```

The runner rejects before build if free bytes are insufficient or the exact target root has an active builder lock. It does not delete locks and does not inspect unrelated processes.

## Cache Lifecycle

Full precompute writes only under:

```text
cache/molhiv/prepared_v3/<preprocessing_id>/<config_hash>/
```

Precompute modes are CPU-only, pass `--precompute_cache_only`, use `cache_scope=full_dataset`, omit graph limits, omit bounded-build flags, and pass no training/evaluator/checkpoint/CUDA options. The Python runner still requires the explicit full-cache approval flag before full V3 cache construction.

Full validation modes are read-only cache validation modes. They pass `--validate_cache_only`, use `cache_scope=full_dataset`, and do not repair or build.

For precompute execution, audit output is written outside the cache root:

```text
results/molhiv/cache_build_audit/<route_id>_precompute_audit.json
```

## Gates

Current gate values are:

- `full_cache_build_approved=true`
- `full_cache_build_complete=false`
- `seed0_integration_approved=false`
- `gpu_training_approved=false`
- `gpu_training_ready=false`
- `paper_exact_reproduction_approved=false`

Completion and strict validation of the exact full cache are required before a separate seed-0 integration gate can be considered.

## Prepared Commands

These commands are prepared but were not executed in this task:

```bash
bash scripts/run_phase_d_molhiv_gpu.sh precompute-corrected-k3r6-v3
bash scripts/run_phase_d_molhiv_gpu.sh precompute-reconstruction-r11-v3
```

Dry preflight commands are safe and do not build:

```bash
bash scripts/run_phase_d_molhiv_gpu.sh precompute-corrected-k3r6-v3 --preflight-only
bash scripts/run_phase_d_molhiv_gpu.sh precompute-reconstruction-r11-v3 --preflight-only
```
