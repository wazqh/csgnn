# MolHIV Paper-Code-Experiment Parity Audit

Generated: 2026-07-11T23:38:25  
Branch: `exp-molhiv`  
Commit: `1e569819448d047013e296fab2c00baa8b3a8067`

## Scope

This is a forensic parity audit. It does not run training, rebuild caches, tune hyperparameters, or modify training code. The current convergence result applies to the new unified configuration only: GINE, BFS-hop PathMask, binary/count CC feature, K=3, R=6, batch size 32, hidden dimension 64, and dropout 0.

## Repository And Evidence Inventory

The worktree was clean before audit outputs were written. Git history and current files were searched for `82.22`, `0.8222`, `78.52`, `0.7852`, `75.58`, `0.7558`, MolHIV strings, k=11/radius-11 terms, path/cycle ordering terms, and Section 4.4 feature names.

Findings:

- `82.22` appears only as an audit note in `docs/molhiv_protocol_audit.md`, introduced after the repository already lacked a recoverable MolHIV legacy backend.
- `0.8222`, `78.52`, `75.58`, and `0.7558` were not found as MolHIV raw artifacts in current files or Git pickaxe history.
- A `0.785200845624` hit exists in a synthetic GRAPH8C parity CSV and is unrelated to MolHIV.
- `codes/experiments/run_ogb_molhiv.py`, `run_original_ablation.py`, and `run_k_sensitivity.py` are dispatcher/parser stubs that call `not_implemented`.
- The only current legacy MolHIV artifact is `results/molhiv/legacy/molhiv_legacy_smoke.csv`, a one-epoch partial-fidelity smoke run using the current GINE-style runner. It is not evidence for 82.22.

Conclusion: the reported 82.22 is currently `number_only_untraceable` inside this repository: no raw run CSV, seed, checkpoint, config, split trace, best epoch, or test evaluation trace was recovered.

## Recovered Architecture

### Simple GNN

The exact MolHIV Simple GNN implementation used for the paper row was not recovered. The current unified Base is:

1. OGB `AtomEncoder(hidden_dim)`.
2. OGB `BondEncoder(hidden_dim)`.
3. Three `GINEConv` layers, each with `Linear(hidden,hidden) -> ReLU -> Linear(hidden,hidden)` MLP.
4. ReLU and dropout after each GINE layer.
5. `global_mean_pool`.
6. Linear graph classifier.

Current v2 Base has 36,993 parameters and descriptive test mean 0.755139, close to the paper's listed 75.58, but this is not a provenance link.

### CSGNN Without CS

The exact MolHIV row is not recovered. The closest generic legacy `CSGNN` class in `codes/synthetic/networks/model.py` is not equivalent to current Base even with CP/CC disabled. It has:

1. Feature encoder: `Linear(input,hidden) -> ReLU -> Linear(hidden,hidden) -> ReLU`.
2. Depth `max(1, cutoff - 1)` unless explicitly overridden.
3. `CSGNNConv` blocks with self term, original-edge term, optional CP term, optional CC term, and an update MLP over concatenated terms.
4. Residual addition when shapes match.
5. `global_add_pool`.
6. `Linear(hidden,hidden) -> ReLU -> dropout -> Linear(hidden,n_classes)` when prediction is enabled.

This explains why a paper row called "CSGNN without CS" could differ materially from "Simple GNN": disabling chordless structure does not necessarily reduce the model to the simple/current GINE Base. It may still contain the CSGNNConv update architecture, residuals, different pooling, depth tied to k, and a different classifier.

### CSGNN Final

The exact MolHIV final architecture is not recovered. The generic final CSGNN path can include CP path supports and CC membership supports inside `CSGNNConv`; ZINC additionally uses a GENConv model with BatchNorm, global add pooling, optional LSTM after pooling, and an 8-dimensional cycle-count node feature.

## Recovered Structural Feature

The implementation corresponding exactly to paper Section 4.4 for MolHIV was not found.

Recovered related feature paths:

- `codes/ZINC/preprocess.py`: `node_cycle_counts` has 8 columns for chordless cycle lengths 4 through 11. Values are first-hit 0/1 indicators per node/length, not raw counts; the code increments only if the entry is zero.
- `codes/csgnn/chordless_features.py`: generic `chordless_node_features` can concatenate log1p CP-hop endpoint counts and a single log1p CC co-membership count.
- Current MolHIV `ccfeat_binary_count`: columns are binary participation by length 3..R followed by `log1p(count)` by length 3..R. For R=6 this is 8 dimensions; for R=11 it would be 18 dimensions.

No runnable legacy MolHIV Section 4.4 feature was recovered, so semantic equivalence with current `ccfeat_binary_count` cannot be established.

## Path Channel Status

The paper text described MolHIV as adding the Section 4.4 feature to a GIN model. The recovered repository does not prove that the reported 82.22 used a path channel. `run_k_sensitivity.py` defaults to `use_cp=True` and `use_cc=True`, but it is a stub and cannot be linked to the result.

Current `full_cem_bfs_cc` definitely uses a path channel: a BFS-hop PathMask adapter after the GINE layers plus the CCFeat adapter. If the old MolHIV row used CC features only, current Full CEM is a different model, not a reproduction.

## Old Training Recipe

Recovered exactly:

- Current stubs parse `ogbg-molhiv` and intended ROC-AUC/OGB-style use, but do not train.
- ZINC legacy code uses Adam at lr 0.001 and batch size 64; this is not MolHIV evidence.

Unknown or contradictory for the 82.22 row: dataset release, exact split, evaluator trace, seed count, epochs, best epoch, early stopping, patience, batch size implementation, hidden dimension, dropout, optimizer details, weight decay, scheduler, positive-class weighting, checkpoint selection, and whether k was validation- or test-selected.

## Current Full CEM Double Counting

`double_count_1hop=True` for the current Full CEM semantics.

Forward sequence:

1. Base GINE layers aggregate original molecular `edge_index` with encoded bond attributes.
2. After all GINE layers, PathMask computes BFS hop supports.
3. Hop 1 support is BFS distance-1, which equals the original directed molecular edge support in the 32-graph diagnostic sample (`hop1_all_equal_sample=True`, 1,082 directed edges).
4. Hop 1 messages are aggregated by summation, transformed by a shared linear layer, shifted by a hop embedding, multiplied by a scalar sigmoid gate initialized to 0.5, and added residually to the GINE hidden state.
5. Therefore original 1-hop neighbors contribute once through GINE and again through PathMask hop 1. Bond attributes are used only in the GINE path; the PathMask duplicate is unbonded.
6. No normalization compensating for this duplication was found.

## Channel Scale Diagnostic

The diagnostic used an untrained current Full CEM model on the first 32 official train graphs, loaded from existing V2 artifacts. No optimizer or training step was run.

Selected row-norm results:

- GINE layer 3 hidden mean: 2.1799.
- Hop-1 raw aggregate mean: 2.6952; gated hop-1 update mean: 4.1059.
- Hop-2 raw aggregate mean: 3.4676; gated hop-2 update mean: 4.1511.
- Hop-3 raw aggregate mean: 3.2731; gated hop-3 update mean: 4.2269.
- Fused after path residual mean: 8.3967.
- CC input row norm mean: 0.5273; CC gated update mean: 1.1612.

Interpretation boundary: these are initialization-scale diagnostics, not trained-performance claims. They do show that the unnormalized hop adapter can dominate the final hidden scale before learning.

## Current CC Feature Distribution

Full-dataset R=6 V2 artifacts cover 41,127 graphs and 1,049,163 nodes.

Binary nonzero node fractions:

- length 3: 0.002806
- length 4: 0.003840
- length 5: 0.129424
- length 6: 0.484167

The count half uses `log1p(raw count)`, with no degree normalization, dataset standardization, or batch normalization at feature construction.

Bounded 32-graph R=11 preprocessing-only sample: R=11 would increase current feature dimension from 8 to 18; among extra bins 7..11, only length 7 was nonzero in that sample (nonzero node fraction 0.022684). This is only a sample and does not replace a full R=11 cache/statistic.

## Paper-Level Interpretation

A. Current K3/R6 Full CEM NO-GO does not invalidate the chordless structural idea. It only rejects expansion of this fixed current configuration on MolHIV.

B. It does not invalidate the synthetic expressiveness result. That result uses a different task family and structural objective.

C. It does not invalidate CCFeat as a molecular feature. The paper-like k=11/Section 4.4 feature and current R=6 binary/count feature are not proven equivalent.

D. It does not invalidate the reported 82.22. The 82.22 result is not currently reproducible from repository artifacts, but the current run is a materially different configuration.

E. Before the MolHIV positive claim is usable, the exact old architecture, feature, split/evaluator, hyperparameter selection, seed protocol, checkpoint/test protocol, and raw result provenance must be recovered or rerun under a faithful reproduction matrix.

## Minimal Targeted Reproduction Matrix

Do not execute these until a seed-0 integration parity stage is accepted.

1. `legacy_simple_gnn_exact`: recovered paper Simple GNN, seed 0, official split if compatible, validation-only checkpoint, test once.
2. `legacy_csgnn_without_cs_exact`: same training recipe but exact no-CS architecture, seed 0.
3. `legacy_csgnn_cc_k11_exact`: exact Section 4.4 CC feature at k=11, no unapproved path substitution, seed 0.
4. `current_gine_base`: current Base, seed 0, as an anchor.
5. `current_gine_ccfeat_R11_no_pathmask`: current GINE plus current R=11 CCFeat only, seed 0.
6. `current_full_cem_K3_R6`: current fixed Full CEM, seed 0, already available but can be used as a matrix reference.

Only after seed-0 parity succeeds: run seeds 0,1,2. Do not use test results to choose among settings.

Proposed commands are conceptual because exact legacy runners do not exist yet:

```bash
# Existing current anchor, not to run in this audit:
bash scripts/run_phase_d_molhiv_gpu.sh convergence-core-v2-seeds012

# New reproduction commands would require adding a faithful legacy runner first:
python codes/experiments/run_molhiv_legacy_exact.py --variant legacy_simple_gnn_exact --seed 0 --dataset ogbg-molhiv --split official --selection_metric valid_rocauc --test_once
python codes/experiments/run_molhiv_legacy_exact.py --variant legacy_csgnn_without_cs_exact --seed 0 --dataset ogbg-molhiv --split official --selection_metric valid_rocauc --test_once
python codes/experiments/run_molhiv_legacy_exact.py --variant legacy_csgnn_cc_k11_exact --seed 0 --dataset ogbg-molhiv --split official --k 11 --selection_metric valid_rocauc --test_once
```

## Audit Outputs

- `results/molhiv/audit/molhiv_paper_code_parity_matrix.csv`
- `results/molhiv/audit/molhiv_legacy_result_provenance.csv`
- `results/molhiv/audit/molhiv_feature_parity.csv`
- `results/molhiv/audit/molhiv_current_channel_scale.csv`

## Unresolved Unknowns

- Exact paper MolHIV code path and commit.
- Whether 82.22 was single seed, mean, best seed, best test across k, validation-selected test, or test-selected result.
- Exact Section 4.4 feature implementation for MolHIV.
- Whether the paper MolHIV model used a path channel.
- Exact batch size implementation and feasibility of batch size 1 with the paper training loop.
- Exact hyperparameter selection source for hidden dimension, dropout, and k.

## Phase D.6 Implementation Correction

After this audit, executable MolHIV variants are governed by a MolHIV-specific
execution contract, not the generic CEM variant registry. Generic registry
names remain usable by non-MolHIV code, but they are not MolHIV execution
contracts and cannot silently fall back to implemented backends.

The historical current implementation class is represented by `pathmask_bfs`
and `full_cem_bfs_cc`. Its raw rows remain unchanged. The implementation
double-counts one-hop neighbors because GINE consumes original molecular edges
and PathMask hop 1 aggregates the same directed support again.

The corrected current implementation class is represented by
`full_cem_no_dup1hop`, `corrected_full_cem`, and
`corrected_full_cem_K3_R6`. In these variants, the original GINE edge channel is
the only hop-1 channel. PathMask starts at hop 2, uses mean aggregation by
default, applies LayerNorm, and initializes path gates to 0.1. CC updates are
also LayerNorm-normalized and initialized with a 0.1 scalar gate.

The explicit non-exact reconstruction class is
`reconstruction_gine_cc_lenbin_R11`: OGB AtomEncoder/BondEncoder with GINEConv,
binary cycle participation bins for lengths 4 through 11, and no PathMask. It
does not claim literal paper GIN. Rows from this variant must carry
`reproduction_fidelity=explicit_nonexact_reconstruction`,
`reconstruction=True`, `not_exact_reproduction=True`, and a list of missing
legacy fields.

The old labels `paperlike_simple_gnn`, `paperlike_csgnn_without_cs`, and
`paperlike_gin_cc_R11` are rejected. `paperlike_gin_cc_R11` must be replaced by
`reconstruction_gine_cc_lenbin_R11` only when the intended experiment is the
explicit non-exact GINE reconstruction. The old 82.22 result remains
unrecovered; future runs are not exact reproductions unless the missing
provenance is recovered.

Reports must use the provenance classes
`historical_current_implementation`, `corrected_current_implementation`, and
`explicit_nonexact_reconstruction`.

## Repaired Runner Identity Boundary

The repaired MolHIV runner treats historical result CSVs and historical
checkpoints as provenance records, not as completion state for new runs. Older
checkpoints lack the repaired checkpoint schema and are rejected before model or
optimizer state is loaded. They are not migrated or rewritten.

New runs separate `training_config_hash`, `code_identity_hash`, and
`run_identity_hash`. The training hash covers canonical behavior-changing data,
model, structural, training, selection, and reproducibility settings, including
MolHIV contract implementation version and structural preprocessing identity.
It excludes output/log/checkpoint paths, timestamps, resume/skip flags, and
seed. The code hash covers Git commit, Git tree hash, source-state digest, and
runner/model/checkpoint/completion schema versions. The run hash combines
training hash, code hash, seed, dataset, protocol, and canonical variant.

Source identity records Git commit, Git tree, dirty status, and a source-state
digest. Official, integration, pilot, convergence, final, reconstruction
performance, and full-dataset training protocols reject dirty worktrees before
dataset loading. `--allow_dirty_worktree` is only for explicitly labeled smoke
development and requires exact source digest match on resume.

Repaired checkpoints live under
`checkpoints/checkpoint_schema_v<V>/<canonical_variant>/<training_config_hash>/seed_<seed>/`
with `best.pt`, `last.pt`, `run_state.json`, `finalization.json`, and
`completion.json`. Checkpoint validation compares schema, code, source,
contract, variant, seed, protocol, structural config, preprocessing, and cache
scope identities before loading any state. Python, NumPy, PyTorch CPU/CUDA RNG,
and DataLoader generator state are stored for epoch-boundary resume.

Final test execution is protected by `finalization.json`. `test_pending` without
a persisted result is fail-closed and never automatically rerun; `test_done` and
`row_committed` recovery reuse persisted metrics. `completion.json` is written
only after the final test result and final row checksum are persisted, and
completion validation requires `test_evaluations=1`, checkpoint checksums, and
matching embedded row identity.

`--skip_completed` now validates `completion.json` before expensive work. If all
requested runs are complete, the training dataset is not loaded. In mixed
matrices, completed seeds avoid model, optimizer, train-loop, validation, and
test execution while incomplete seeds proceed normally. A valid completion
without `--skip_completed` fails rather than rerunning into the same directory.

## Phase D.7 Cache Boundary Correction

MolHIV structural cache construction is now separated from model training for
corrected and reconstruction contracts. Existing schema V2 artifacts remain
historical current-implementation evidence only:
`CEM_CACHE_SCHEMA_VERSION_V2 = 2`,
`PREPROCESSING_VERSION_V2 = "molhiv_cem_v2"`. They are not migrated, copied,
or accepted as corrected/reconstruction cache hits.

Corrected and reconstruction contracts resolve to schema V3:
`CEM_CACHE_SCHEMA_VERSION_V3 = 3`,
`PREPROCESSING_VERSION_V3 = "molhiv_cem_v3_semantic_cache"`. The V3 root layout
is `cache/molhiv/prepared_v3/{preprocessing_id}/{config_hash}/`, with bounded
CPU smoke caches isolated under `cache/molhiv/smoke_prepared_v3/`.

The V3 config hash is a SHA-256 digest of canonical model-independent
preprocessing JSON. It includes dataset/release, source graph digest version,
path semantics and stored hop range, path backend/directedness/duplicate
policy, cycle backend, CC encoding, length bins, binary/count channels, value
transform, artifact format, schema, and preprocessing version. It excludes
variant alias, backbone, hidden dimension, dropout, number of layers, optimizer,
learning rate, path and CC gate initializations, LayerNorm, model-side fusion,
seed, device, timestamps, output paths, and git commit. Git commit and tree are
recorded as provenance only.

Alias-independent identity is required. `full_cem_no_dup1hop`,
`corrected_full_cem`, and `corrected_full_cem_K3_R6` share
`bfs_exact_hops_2_3__cc_len3_6_binary_logcount` and the same V3 hash at K=3,
R=6. The R11 reconstruction uses `path_none__cc_len4_11_binary` and a different
hash.

V3 stores only graph-derived features consumed by the contract. Corrected K=3
stores exactly PathMask hops `[2,3]`; hop 1 remains the original GINE molecular
edge channel and is not stored or counted as V3 PathMask support. The R11
reconstruction stores no path hops and only binary cycle-length bins 4..11.

Cache scope is explicit. A bounded 32-graph smoke cache records exact graph
indices and can validate only that bounded scope; it cannot satisfy a
full-dataset request. Full-dataset corrected/reconstruction training must pass
`--require_complete_cache` and load an already complete V3 cache before model
construction. Training never performs implicit V3 cache construction. Cache
build, validation, and load are distinct APIs, and validation-only mode does not
repair or create cache artifacts.

This change is lifecycle and provenance work only. It does not modify model
forward semantics, adapter numerical behavior, optimizer, epoch budget, split,
evaluator, checkpoint/resume behavior, or result summary logic. It also does
not authorize corrected or reconstruction performance runs, full 41,127-graph
V3 preprocessing, or seed-0 integration cache construction.

## Phase D.8 Study-Result Isolation

Repaired MolHIV summaries now require explicit `study_id` and
`comparison_group_id`. The study ID is the output namespace for one planned
protocol, and the comparison group identifies variants intended for a controlled
matched-seed comparison. These identifiers are not inferred from filenames,
directories, timestamps, or variant names. Smoke, cache-only, dry-run, disabled,
and historical identity-missing rows use `not_applicable` or remain unverified
and do not enter repaired performance summaries.

Per-variant summaries group by exact study, protocol, dataset/release/split,
evaluator, runner/model schema, implementation identity, code identity,
canonical variant, model/backbone settings, structural cache and path/CC
semantics, training hyperparameters, validation-selection policy,
deterministic/precision settings, and `training_config_hash`. Seeds are
observations, not grouping keys. Equal training hashes with disagreeing fixed
fields are integrity errors; equal fixed fields with different training hashes
remain separate groups.

Cross-variant treatment effects pair rows only by the same `study_id`,
`comparison_group_id`, and seed, then validate invariant fields. The comparison
spec declares `treatment_axis`; current controlled comparisons use
`variant`. Allowed variant-axis differences are limited to variant and
implementation identity, structural feature/treatment fields, structural config,
preprocessing identity, and parameter count. Dataset, split, evaluator,
backbone family, hidden dimension, layers, dropout, readout, training settings,
selection policy, schemas, code identity, and seed must match, or the pair is
rejected with every mismatched field reported.

Validation is the sole decision metric. Summaries record validation n, mean,
sample standard deviation, stderr, Student-t 95% CI, min, max, CI method, and
small-sample warning. Test fields are separately named, descriptive only, and
carry `test_used_for_configuration_selection=False`. Paired validation effects
use `valid_*` delta fields; paired test effects use `_descriptive` fields and
must not feed Go/No-Go helpers.

Repaired outputs are study-specific: `<study_id>_summary.csv` and
`<study_id>_paired_effects.csv`. Historical v1/v2 outputs are not overwritten,
not backfilled with repaired IDs, and not compared automatically with repaired
runs. `skipped_completed` reuses a validated completed row and cannot create a
second statistical observation.

Cost accounting is separated into `study_plan`, `run_actual`, and
`study_actual` records. Manifest updates are atomic, keyed upserts. Adding a
plan preserves actual records, completing a run or study updates only the exact
key, reruns are idempotent, completed rows cannot regress to planned, failed
rows require valid completion evidence before becoming completed, and skipped
completed runs add zero new GPU cost.
