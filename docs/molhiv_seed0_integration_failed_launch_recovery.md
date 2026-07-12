# MolHIV Seed-0 Failed Launch Recovery

Phase D.9B produced a failed partial seed-0 integration attempt under commit
`a440f0cee831644582469a34f297f1e1eb13799c`.

The approved launch passed the GPU-1 ownership preflight, approval validation,
full-cache validation, CUDA physical/logical mapping, and CUDA runtime
validation. Execution then partially ran under physical GPU `1`, logical
`cuda:0`, with `CUDA_VISIBLE_DEVICES=1`.

The Base run wrote a completed run row, one learning-curve epoch row,
`best.pt`, `last.pt`, `run_state.json`, `finalization.json`, and
`completion.json`. That row is not accepted as recovery evidence because the
study matrix did not complete and the process was started without the required
CuBLAS workspace setting.

The corrected variant failed during run-identity construction before corrected
training:

```text
AttributeError("'MolHIVStructuralPreprocessingSpec' object has no attribute 'path_semantics'")
```

The failure path was:

```text
run_training -> build_run_identities -> canonical_training_config -> structural_identity_config -> spec.path_semantics
```

The previous shell preflight missed this because it validated approvals, cache
state, and GPU mapping, but did not invoke the real canonical training identity
construction path for all three variants.

A separate launch warning showed deterministic algorithms were enabled while
`CUBLAS_WORKSPACE_CONFIG` had not been exported before Python startup. This is
classified as a reproducibility environment gap, not a model-semantics
corruption claim.

No scientific result is accepted from the failed attempt. The old root is
preserved as failed-attempt provenance:

- `results/molhiv/integration_v3_seed0/`
- `logs/molhiv/integration_v3_seed0/`
- `results/molhiv/learning_curves/integration_v3_seed0_learning_curves.csv`

The recovery is isolated under:

- study: `molhiv_seed0_integration_v3_recovery1`
- protocol: `integration_v3_recovery1`
- results: `results/molhiv/integration_v3_seed0_recovery1/`
- logs: `logs/molhiv/integration_v3_seed0_recovery1/`
- learning curves: `results/molhiv/learning_curves/integration_v3_seed0_recovery1_learning_curves.csv`

The scientific matrix is unchanged: `base`,
`corrected_full_cem_K3_R6`, and `reconstruction_gine_cc_lenbin_R11` at seed
`0`, one epoch, official OGB split/evaluator, validation-best restoration, and
one descriptive test evaluation.

The original mode `integration-seed0-v3` is disabled and superseded by
`integration-seed0-v3-recovery1`. Pilot, final, and general GPU training remain
unapproved.
