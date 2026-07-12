# MolHIV Protocol Audit

Phase D targets only `ogbg-molhiv`.

## Existing Runner Status

`codes/experiments/run_ogb_molhiv.py` exists but is a stub. It parses an
`ogbg-molhiv` CLI and then calls `not_implemented("ogbg-molhiv official-split
training backend")`. `codes/experiments/run_ogb_graph.py` is also a generic OGB
stub and does not provide a reusable training backend.

## Legacy Original-Paper Implementation

The exact MolHIV legacy configuration that produced the previously cited 82.22
ROC-AUC cannot be fully recovered from the current codebase.

Recovered or partially recoverable:

- Backbone: closest recoverable implementation is a GINE-style molecular graph
  model using OGB `AtomEncoder` and `BondEncoder`.
- Structural feature: legacy CSGNN is registered as `legacy_csgnn_original` in
  the variant registry, but an exact original MolHIV structural recipe is not
  present as runnable code.
- Split/evaluator: Phase D uses the official OGB split and official OGB
  `Evaluator(name="ogbg-molhiv")`.
- Random seeds: Phase D supports explicit `--seeds`.

Unknown or unrecovered:

- Hidden dimension for the reported legacy MolHIV row.
- Layer count.
- Optimizer, scheduler, early stopping, and batch size for the reported row.
- Exact path/cycle radius and whether it used the same settings as ZINC.
- Whether the reported 82.22 was from one seed or an aggregate.

Therefore legacy MolHIV runs in Phase D are marked `legacy_fidelity=partial`.

## Edge Preservation

The unified runner stores and checks the original `edge_index` and `edge_attr`
before structural preprocessing. CCFeat only adds node features. PathMask adds
separate hop channels and does not mutate molecular bonds. Chordless-cycle
pruning is witness-level preprocessing and does not delete chemical bonds.

## Smoke Subsets and Evaluation Protocol

Limited smoke runs use deterministic class-aware subsets of the official OGB
train, validation, and test splits. They do not move graphs between splits and
are marked `protocol=smoke`, `smoke_only=True`, and
`exclude_from_final_summary=True`. The default smoke subset seed is 0 with
64/32/32 train/valid/test graphs, selected to include both positive and negative
labels in every reduced split when available.

ROC-AUC is checked before evaluator calls. Full, integration, pilot, and final
runs raise an error if a split is single-class; smoke runs may report
`run_status=smoke_metric_undefined` with a NaN metric but never fabricate a 0.5
ROC-AUC.

The training loop selects checkpoints using validation ROC-AUC only. Test
ROC-AUC is evaluated exactly once after restoring the validation-best state.

## Timing Semantics

MolHIV result rows use non-overlapping timing fields:

- `preprocess_time_sec`: structural preprocessing and artifact-load accounting.
- `cache_state`: `none`, `cold`, `warm`, or `mixed`. Base and
  `parameter_matched_base` report `none` because they do not build or consume
  structural artifacts.
- `cold_preprocess_time_sec`: time spent creating previously absent structural
  artifacts.
- `warm_artifact_load_time_sec`: time spent loading existing structural
  artifacts.
- `path_compile_time_sec`, `cycle_enum_time_sec`, and
  `feature_build_time_sec`: structural preprocessing subcomponents.
- `train_time_sec`: optimizer-step time across training batches.
- `eval_time_sec`: validation evaluation time, including epoch validation and
  final validation after restoring the best checkpoint.
- `inference_time_sec`: final test evaluation time only.
- `total_wall_time_sec`: wall-clock time from dataset/preprocessing start
  through final test evaluation for the row. For backward compatibility,
  `total_time_sec` is written with the same value.

Older smoke rows before this schema update wrote `total_time_sec` from the
training/evaluation section only, so `preprocess_time_sec + train_time_sec`
could exceed `total_time_sec`. Those rows remain valid smoke-path checks but
are not final timing records.

## Structural Cache Provenance

The original MolHIV structural cache roots under `cache/molhiv/prepared/` are
legacy-unversioned. They encode variant/K/R in the path, but path-only
provenance is insufficient because individual artifacts do not carry the
structural configuration, graph digest, cache schema, preprocessing version, or
manifest-level completeness proof. Those roots are preserved for audit only and
are marked `legacy_unversioned_not_for_official_runs`; convergence and final
runs must not read them.

Official structural caches use schema V2:

- `CEM_CACHE_SCHEMA_VERSION = 2`
- `PREPROCESSING_VERSION = "molhiv_cem_v2"`
- root:
  `cache/molhiv/prepared_v2/{variant}/K{K}_R{R}/{config_hash}/`
- manifest: `cache_manifest.json`
- artifacts: `artifacts/graph_00000000.pt` through
  `artifacts/graph_00041126.pt`

The V2 `config_hash` is a SHA-256 digest of canonical JSON with sorted keys and
stable separators. Inputs include dataset, dataset release, variant, K, R,
PathMask backend, path-enumeration backend, cycle-enumeration backend, CC feature
variant, hop-weight-sharing mode, path/cycle length bounds, preprocessing
version, cache schema version, and source-graph-digest version. It excludes
absolute output paths, timestamps, devices, training seeds, labels, split
membership, and metrics.

Every artifact records schema/preprocessing version, dataset/release, graph id,
variant, K/R, backends, config hash, source graph digest, original edge-index
and edge-attribute digests, node/edge counts, structural support counts,
`ccfeat_dim`, hop levels present, edge-preservation flags, and creating git
commit. The payload stores only split-independent structural tensors such as
`ccfeat` and hop edge indices. It does not store labels, train/valid/test
membership, model checkpoints, validation metrics, test metrics, or result/log
paths.

The source graph digest is deterministic over number of nodes, original node
features, and directed `edge_index` with aligned `edge_attr` in canonical order.
It is invariant to tensor contiguity and independent of labels or split
membership, while detecting changed node features, edges, or edge attributes.

Before a structural artifact is treated as a cache hit, the loader validates the
manifest, config hash, schema version, preprocessing version, dataset/release,
graph id, current source graph digest, artifact metadata, required tensors, and
edge-preservation flags. Missing, corrupt, zero-byte, stale, mismatched, extra,
or incomplete artifacts are not accepted as official cache hits. Valid official
states are `cold`, `warm`, or `mixed` after V2 validation. `base` and
`parameter_matched_base` use `cache_state=none` and do not resolve a V2
structural cache root.

## Semantic Structural Cache V3

Schema V2 is a historical boundary for completed current-implementation runs.
The constants remain available as `CEM_CACHE_SCHEMA_VERSION_V2 = 2` and
`PREPROCESSING_VERSION_V2 = "molhiv_cem_v2"`. Historical V2 artifacts are not
rewritten, relabeled, migrated, or copied into V3 roots. A V2 artifact can only
be reused for its exact historical contract identity, schema version,
preprocessing version, config hash, source graph digest, artifact metadata, and
complete manifest. Corrected and reconstruction contracts never resolve to V2.

Schema V3 is the corrected/reconstruction structural cache boundary:

- `CEM_CACHE_SCHEMA_VERSION_V3 = 3`
- `PREPROCESSING_VERSION_V3 = "molhiv_cem_v3_semantic_cache"`
- default root:
  `cache/molhiv/prepared_v3/{preprocessing_id}/{config_hash}/`
- bounded smoke root:
  `cache/molhiv/smoke_prepared_v3/{preprocessing_id}/{config_hash}/`

The V3 identity is a model-independent
`MolHIVStructuralPreprocessingSpec`. Its canonical JSON includes dataset and
release, official graph count, source graph digest version, cache schema,
preprocessing version, artifact format, PathMask enablement, path support
semantics, path backend, stored hop range, directedness, duplicate policy,
cycle backend, CC encoding, cycle length bins, CC channels, and count transform.
It excludes requested variant aliases, backbone type, hidden dimension, dropout,
number of layers, optimizer, learning rate, gate initializations, LayerNorm,
model-side aggregation/fusion, output paths, seed, device, timestamps, and git
commit. Git commit and tree are provenance fields, not semantic hash inputs.

Canonical V3 preprocessing IDs currently defined are:

- `bfs_exact_hops_2_3__cc_len3_6_binary_logcount` for corrected K=3/R=6 Full
  CEM. It stores BFS exact hops 2 and 3, cycle bins 3..6, binary channels, and
  log1p count channels.
- `path_none__cc_len4_11_binary` for the explicit GINE CC R11 reconstruction.
  It stores no path hops and binary cycle bins 4..11.
- `path_none__cc_len3_6_binary_logcount` for corrected CC-only R6 if that
  contract is represented later.

Aliases `full_cem_no_dup1hop`, `corrected_full_cem`, and
`corrected_full_cem_K3_R6` share the same V3 preprocessing ID and config hash
when K=3 and R=6. The requested producer variant may appear in manifest
provenance, but it is absent from canonical semantic JSON and does not affect
cache identity.

V3 artifacts store graph-derived structural supports/features only. Corrected
PathMask stores only consumed hop levels 2..K; for K=3,
`hop_levels_present=[2,3]` and hop 1 is absent. Reconstruction R11 stores
`hop_levels_present=[]` and an empty path payload. V3 records original
`edge_index` and `edge_attr` digests separately and does not count original
GINE one-hop edges as PathMask support. For corrected V3 caches,
`num_path_support_edges_built == num_path_support_edges_consumed`.

Every V3 cache has `cache_scope=full_dataset` or `bounded_smoke`. Full-dataset
scope requires all 41,127 official graph indices exactly once before
`cache_complete=True`. Bounded smoke scope records exact graph indices and a
`graph_indices_digest`; it can be complete only for that bounded set and cannot
satisfy full-dataset training.

V3 lifecycle APIs are separated:

- `build_v3_cache(...)` writes artifacts under a project-local `build.lock`,
  uses atomic temporary-file replacement, validates artifacts, and only then
  publishes a complete manifest.
- `validate_v3_cache(...)` reads and validates existing manifests/artifacts. It
  does not create or repair artifacts, manifests, build state, or temporary
  cache files.
- `load_v3_cache(...)` validates a complete cache and then loads artifacts. It
  does not build on miss.

Normal corrected/reconstruction full-dataset training must pass
`--require_complete_cache` and must find an exact complete V3 full-dataset
cache before model construction and before epoch 1. Without that flag, the
runner rejects the command with
`full-dataset structural training requires an explicitly prebuilt and validated
cache`. Cache miss, wrong scope, wrong hash, incomplete manifest, corrupt
artifact, or source graph digest mismatch is a hard error.

Task-3 CPU smoke modes are cache-only and bounded to at most 32 official graph
IDs. They use `--precompute_cache_only` or `--validate_cache_only`,
`--cache_scope bounded_smoke`, `--cache_limit_graphs 32`, `--device cpu`, and
the smoke V3 cache root. They do not construct the training model, optimizer,
checkpoints, validation/test evaluation, or CUDA preflight. Full-cache build
modes are intentionally not exposed; seed-0 integration cannot build a full V3
cache because corrected/reconstruction performance runs are not authorized and
full-dataset structural training requires a prebuilt validated cache.

## Pilot Controls

Pilot summaries use Student-t 95% intervals for `n >= 2`:
`mean +/- t_(0.975,n-1) * sample_std / sqrt(n)`. The runner uses
`scipy.stats.t.ppf` when available and an internal critical-value table for
common small-sample degrees of freedom otherwise. For `n = 0`, mean and interval
fields are undefined. For `n = 1`, the mean is recorded and the standard
deviation/interval are undefined. Rows mark `small_sample_warning=True` for
`n < 5`. The `n = 3` pilot therefore uses Student-t, not a normal 1.96
approximation.

Treatment-effect intervals are paired: each delta is computed as
`treatment_seed - base_seed` using matched seeds only. Unmatched treatment or
control seeds are excluded from the paired uncertainty estimate.

The strict `parameter_matched_base` is a neutral residual node adapter:
`h_out = h + MLP_neutral(h)`. The adapter width is selected by a parameter-count
search only; no validation or test metric is inspected. For the Phase D GINE
configuration, `full_cem_bfs_cc` has 46084 parameters and
`parameter_matched_base` has 46087 parameters, a 0.006510% difference
(`within_1pct`). The control has no PathMask or CCFeat inputs, does not read
structural artifacts, preserves original `edge_index` and `edge_attr`, retains
the same GINE depth, and all added adapter parameters participate in backward
passes.

Use `--precompute_cache_only` to compile structural artifacts without model
construction, optimizer construction, validation, test evaluation, or training.
The supported precompute variants are `ccfeat_binary_count`, `pathmask_bfs`,
and `full_cem_bfs_cc`. Base and `parameter_matched_base` are rejected for
precompute because they should not create structural cache files. The precompute
report records expected/actual cache file counts, completeness, cache state,
cold/warm counts, and cache size. For full official MolHIV the expected artifact
count is 41127.

Future training writes one learning-curve row per epoch under
`results/molhiv/learning_curves/`. Rows include train loss, validation ROC-AUC,
whether validation improved at that epoch, whether the epoch became the restored
best checkpoint, learning rate, epoch train/validation timing, checkpoint-saved
status, and run status/error fields. The existing 5-epoch pilot did not contain
sufficient per-epoch logs for reconstruction, so the audit marks those learning
curves as `insufficient_logging`.

Convergence pilots are predefined and validation-driven:

- `convergence-core-seeds012`: variants `base`, `parameter_matched_base`, and
  `full_cem_bfs_cc`; seeds `0,1,2`; 30 epochs; patience 10; full official OGB
  split/evaluator; GINE; K=3; R=6; CUDA.
- `convergence-components-seeds012`: variants `base`, `ccfeat_binary_count`,
  `pathmask_bfs`, and `full_cem_bfs_cc`; otherwise the same settings.

Convergence rows use `protocol=convergence_pilot`, `pilot_only=True`,
`exclude_from_final_summary=True`,
`configuration_selection_source=predefined_or_validation`,
`test_used_for_configuration_selection=False`,
`selection_metric=valid_rocauc`, `checkpoint_selection_split=valid`, and
`test_evaluations=1`. Test ROC-AUC is evaluated exactly once after restoring
the validation-best checkpoint and is not used to choose epoch budget, patience,
architecture, K, R, hidden dimension, or learning rate.

Summary isolation is explicit. Smoke, integration, pilot, convergence, final,
and legacy rows are filtered into their own summary scopes. Legacy partial
reproduction rows are never mixed with unified CEM summaries.

## Convergence Core V2 Preparation

The completed `convergence-core-seeds012` result is preserved as the v1
convergence pilot under `results/molhiv/convergence_core/`,
`logs/molhiv/convergence_core/`, and
`results/molhiv/learning_curves/convergence_core_learning_curves.csv`. It used
variants `base`, `parameter_matched_base`, and `full_cem_bfs_cc`; seeds
`0,1,2`; maximum 30 epochs; patience 10; full official MolHIV split/evaluator;
GINE; K=3; R=6; CUDA. The raw metrics are not rewritten.

The v1 audit found that Base and ParameterMatchedBase did not have per-epoch
learning-curve rows, while Full CEM did. It also found validation-curve boundary
signals: Base seed 0 selected epoch 30, Full CEM seed 2 selected epoch 28, and
Full CEM seed 1 still had a positive late validation slope. The decision to
prepare a 50-epoch v2 core run is based only on validation learning curves,
best-epoch distribution, and logging completeness. Test ROC-AUC was not used.

`convergence-core-v2-seeds012` is the clean v2 protocol. It uses the same
dataset, official split/evaluator, GINE backbone, variants, seeds, K, R, and
CUDA device policy as v1, but increases the maximum epoch budget to 50 and
records `protocol=convergence_pilot_v2`,
`configuration_selection_source=validation_curve_audit_v1`,
`test_used_for_configuration_selection=False`, `epoch_budget_previous=30`,
`epoch_budget_current=50`, and
`epoch_budget_change_reason=validation_curve_boundary_and_logging_gap`.

V2 learning curves are written to
`results/molhiv/learning_curves/convergence_core_v2_learning_curves.csv`.
Every variant, including `base` and `parameter_matched_base`, uses the same
epoch writer. Each completed epoch records train loss, validation ROC-AUC,
learning rate, validation-improved status, best-valid-so-far, best-epoch flag,
epoch train/validation timing, checkpoint-saved status, early-stop counter,
early-stop trigger status, run status, error, and config hash. Learning-curve
rows are merged atomically by `(track, protocol, variant, seed, epoch,
config_hash)` so separate variant invocations cannot overwrite each other.

Historical V2 convergence checkpoints were stored under
`results/molhiv/convergence_core_v2/checkpoints/<variant>/seed_<seed>/` as
`best.pt`, `last.pt`, and `state.json`. Those files are historical records only.
They do not carry the repaired checkpoint schema, Git tree identity, source-state
digest, completion schema, or run identity. The repaired runner rejects
schema-less and older-schema checkpoints before loading model, optimizer,
scheduler, scaler, RNG, or data-order state. Historical checkpoints are not
rewritten, migrated, copied, or automatically discovered as valid repaired
checkpoints.

Repaired MolHIV checkpoints use configuration-specific directories:
`checkpoints/checkpoint_schema_v<V>/<canonical_variant>/<training_config_hash>/seed_<seed>/`.
This prevents collisions between variant/seed pairs that differ by behavioral
configuration, corrected implementation version, structural cache identity, Git
tree, or checkpoint schema. Each directory can contain `best.pt`, `last.pt`,
`run_state.json`, `finalization.json`, and `completion.json`.

The repaired identity model separates three hashes:

- `training_config_hash`: SHA-256 of canonical JSON for behavior-changing data,
  model, structural, training, selection, and reproducibility settings. It
  excludes output/log/checkpoint paths, timestamps, hostname/PID, `--resume`,
  `--skip_completed`, and seed. It includes MolHIV contract implementation
  ID/version, runner/model schema versions, and structural preprocessing/config
  identity.
- `code_identity_hash`: SHA-256 over Git commit, Git tree hash, source-state
  digest, runner schema, model schema, checkpoint schema, and completion schema.
- `run_identity_hash`: SHA-256 over training hash, code hash, seed, dataset,
  protocol, and canonical variant.

Source identity records `git_commit`, `git_tree_hash`, `worktree_dirty`, and
`source_state_digest`. Clean trees hash commit/tree only. Dirty development
smoke identities hash commit/tree, tracked binary diff, staged diff,
non-ignored untracked paths, and each untracked file digest. Official,
integration, pilot, convergence, final, reconstruction performance, and
full-dataset training protocols reject dirty worktrees before dataset loading.
Dirty runs are allowed only for explicitly labeled smoke development with
`--allow_dirty_worktree`, and such checkpoints resume only under the identical
source-state digest.

Repaired checkpoint validation compares schema versions, Git commit/tree/source
digest, code/training/run hashes, MolHIV contract implementation ID/version,
canonical variant, seed, protocol, structural config hash, preprocessing ID,
cache schema/version, and cache scope before any state is loaded. All mismatched
fields are reported together; there is no best-effort or partial resume mode.
New checkpoints persist Python, NumPy, PyTorch CPU, CUDA RNG state, and the
training DataLoader generator state needed for epoch-boundary resume.

`run_state.json` is an informational journal with `initialized`, `training`,
`early_stopped`, `max_epoch_reached`, `finalizing`, `completed`, and `failed`
style states. It is not authoritative for state restoration; checkpoint payloads
remain authoritative.

Final test execution is guarded by `finalization.json`. The state machine is
`not_started -> validation_restored -> test_pending -> test_done -> row_committed -> completed`.
The runner restores and validates the best checkpoint before final test, records
`test_pending`, evaluates test once, persists `test_done` with metrics, persists
the final row and checksum, then writes `completion.json`. If recovery sees
`test_pending` without a persisted result, it fails closed as ambiguous and does
not rerun test. `test_done` and `row_committed` recovery reuse the persisted
test result and do not evaluate test again. There is intentionally no automatic
rerun-test flag.

`completion.json` is written only after the final test result and final row are
durably recorded. Completion validation checks completed status, exact identity,
`test_evaluations=1`, final-row checksum, checkpoint checksums, finalization
state, and embedded final-row identity.

`--skip_completed` now performs real pre-execution skipping. The runner resolves
contracts, source identity, canonical training config, hashes, and
configuration-specific completion paths first. If every requested run has a
valid completion record, training data are not loaded. In mixed matrices, only
incomplete runs proceed to dataset/model/optimizer/training/evaluation work;
completed seeds reuse the validated embedded final row. Without
`--skip_completed`, a valid completion in the target directory is a hard error.

Structural run rows now record `cache_created_git_commit`,
`cache_validated_by_git_commit`, and `provenance_warning` in addition to schema,
preprocessing version, structural config hash, manifest path, source graph digest
validation, and provenance status. For the current Full CEM V2 cache, the cache
was created at `e6548ee` and later validated by the committed runner; rows mark
`provenance_warning=precommit_cache_build` and
`cache_provenance_status=validated_v2_with_warning`. Base controls record
`cache_state=none`, empty structural cache fields, and
`cache_provenance_status=not_applicable`.

## Molecular Environment Preflight

Every non-dry-run MolHIV command now runs a strict molecular environment
preflight before loading OGB data. The preflight imports RDKit, OGB, PyTorch,
PyG, pandas, scipy, and scikit-learn; parses benzene and aspirin with RDKit;
and rejects ABI warning text such as `_ARRAY_API not found`. Result rows record
NumPy, RDKit, OGB, PyTorch, and PyG versions plus preflight status.

## Unified CEM Reuse

The unified Phase D runner reuses:

- OGB `PygGraphPropPredDataset(name="ogbg-molhiv")`;
- official `dataset.get_idx_split()`;
- official `Evaluator(name="ogbg-molhiv")`;
- `AtomEncoder`;
- `BondEncoder`;
- original `edge_index`;
- original `edge_attr`;
- MolHIV-specific execution-contract metadata.

Generic CEM variant-registry names are not executable MolHIV contracts. The
MolHIV runner resolves `codes/csgnn/molhiv_contracts.py` before environment
loading, dataset loading, cache lookup, or model construction, and refuses
silent fallback when a name claims unsupported semantics.

## Phase D.6 Corrected Channel Semantics

The historical current implementation class is preserved under the executable
labels `pathmask_bfs` and `full_cem_bfs_cc`. Its semantics double-count the
original one-hop support: the base GINE convolution consumes the original
bond-aware `edge_index`/`edge_attr`, and the BFS PathMask hop-1 support equals
the same directed molecular edge support and is aggregated again without bond
attributes. Existing negative/neutral results apply only to that implementation
and must not be generalized to the paper setup.

The corrected current implementation class uses `full_cem_no_dup1hop`,
`corrected_full_cem`, or the script-facing `corrected_full_cem_K3_R6` label.
Their semantics are:

- hop 1 comes only from the original GINE edge channel;
- PathMask extra hops start at 2;
- original `edge_index` and `edge_attr` are preserved;
- no invented bond types are assigned to extra-hop channels;
- extra-hop messages use mean aggregation by default;
- extra-hop channels use LayerNorm and gates initialized to 0.1;
- CC updates use `lambda_cc * LayerNorm(MLP_CC(z_v))` with
  `lambda_cc` initialized to 0.1;
- result rows record `hop1_source`,
  `pathmask_extra_hops_start`, `double_count_1hop`, `path_aggregation`,
  `path_message_norm`, `path_gate_init`, `cc_gate_init`, and `channel_norm`.

The current R=6 CC feature is explicitly labeled
`ccfeat_binary_count_R6`: binary cycle-length participation plus
`log1p(count)` for lengths `3..R`.

The explicit non-exact reconstruction class is
`reconstruction_gine_cc_lenbin_R11`: OGB `AtomEncoder`/`BondEncoder` with
GINEConv, no PathMask, and binary cycle-length participation bins for
`4,5,6,7,8,9,10,11`. It is not literal paper GIN and is not an exact paper
reproduction. It is marked with
`reproduction_fidelity=explicit_nonexact_reconstruction`,
`reconstruction=True`, `not_exact_reproduction=True`, and
`missing_legacy_fields_json`.

The old labels `paperlike_simple_gnn`, `paperlike_csgnn_without_cs`, and
`paperlike_gin_cc_R11` are rejected as MolHIV execution contracts. In
particular, `paperlike_gin_cc_R11` is not silently aliased; the available
replacement is `reconstruction_gine_cc_lenbin_R11`.

Future MolHIV reports must distinguish
`historical_current_implementation`, `corrected_current_implementation`, and
`explicit_nonexact_reconstruction`. The old 82.22 MolHIV result remains
unrecovered from repository provenance and should not be claimed as exactly
reproduced by these labels.

## Phase D.8 Repaired Study Results

Repaired MolHIV result rows now carry explicit `study_id` and
`comparison_group_id`. `study_id` names one planned protocol and output
namespace, while `comparison_group_id` names the variants intended for a
controlled comparison. These values are not inferred from a directory,
timestamp, result filename, or variant name. Development smoke and cache-only
operations use `not_applicable` and do not enter performance summaries.

Performance summaries are exact per-variant groups. Seed is the observation
axis and is not a grouping field; each seed may appear at most once inside one
exact group. Group identity includes study, comparison group, exact protocol,
dataset/release/split/evaluator, runner/model schema, implementation and code
identity, canonical variant, backbone/model fields, structural cache and path/CC
semantics, optimizer/training fields, validation-selection policy, deterministic
flags, precision mode, and `training_config_hash`. If a shared
`training_config_hash` has disagreeing fixed fields, summary generation fails.
If fixed fields agree but `training_config_hash` differs, rows are not merged.

Cross-variant effects pair treatment and control by
`study_id`, `comparison_group_id`, and seed. The comparison spec declares a
single `treatment_axis`; current controlled MolHIV comparisons use
`treatment_axis=variant`. Variant-axis differences may include requested or
canonical variant, implementation ID/version, structural feature presence,
path/CC treatment fields, structural config, preprocessing identity, and
parameter count. Dataset, split, evaluator, backbone family, hidden dimension,
layer count, dropout, readout, optimizer/training settings, selection policy,
runner/model schema, code identity, and seed must match. Every mismatched
invariant is reported and the pair is rejected.

Validation remains the only decision metric. Per-variant summaries record
`valid_n`, mean, sample standard deviation, stderr, Student-t 95% CI, min, max,
`valid_ci_method=student_t`, and `small_sample_warning=True` for `n < 5`.
Test statistics are computed separately as descriptive fields with
`test_descriptive_only=True` and
`test_used_for_configuration_selection=False`; they must not select variants,
K/R, hidden dimensions, dropout, epoch budget, or Go/No-Go status.

Paired treatment-effect exports are study-specific:
`<result_root>/<study_id>_paired_effects.csv`. The canonical file contains one
aggregate row per treatment-vs-control comparison; seed-level diagnostics are
written separately as `<study_id>_paired_effect_seed_diagnostics.csv` when
retained. Validation
aggregate fields include `valid_paired_n`, `valid_mean_delta`, delta sample
standard deviation, stderr, Student-t 95% CI, and positive/negative/zero seed
counts. Test aggregate fields use the `_descriptive` suffix and are marked
descriptive only. Missing treatment/control seeds are recorded explicitly, and
duplicate seed observations fail.

Historical v1/v2 raw rows and summaries are not rewritten or assigned repaired
identities. Rows missing the repaired identity and completion metadata do not
enter repaired summaries. A future read-only historical import must mark
`historical_unverified_identity=True` and keep those rows isolated from repaired
study outputs.

Run-row merging is keyed by `run_identity_hash`. Identical duplicate rows are
deduplicated, conflicting duplicate identities fail, and a `skipped_completed`
event reuses the already validated completed row rather than creating a second
statistical observation.

The cost manifest now uses keyed upserts and three record types:
`study_plan`, `run_actual`, and `study_actual`. Plans record planned variants,
seeds, max epochs, command, estimate, creation time, and `status=planned`.
Run actuals record exact run identity, variant, seed, epochs, wall/train/eval/
inference time, peak memory, cache state, result row checksum, completion time,
and `status=completed`. Study actuals record completed/failed/skipped counts,
actual wall time and GPU hours, result/summary/effect/learning-curve paths, and
terminal status. Adding a plan does not erase actuals, rerunning updates is
idempotent, completed records cannot regress to planned, failed records cannot
become completed without completion evidence, and `skipped_completed` adds no
new GPU cost. Skip accounting keeps command invocations, individually skipped
run identities, and posthoc completion scans as separate quantities.

`scripts/run_phase_d_molhiv_gpu.sh pilot-seeds012-v3 --preflight-only`
validates `configs/molhiv_pilot_seeds012_approval.yaml` and prints the exact
nine-run `pilot_v3` matrix without loading OGB, invoking CUDA, constructing a
model, or writing results. The non-preflight mode is the only enabled pilot
mode and remains scoped to physical GPU 1, complete V3 cache validation,
isolated pilot roots, validation-only decisions, and descriptive-only test
reporting. Older pilot placeholders and all final modes remain disabled.

## Phase D Files

Files added or modified:

- `codes/csgnn/molhiv_study_results.py`
- `codes/experiments/run_molhiv.py`
- `codes/scripts/validate_molhiv_pilot_seeds012_approval.py`
- `codes/tests/test_molhiv_pilot_seeds012_approval.py`
- `configs/molhiv_pilot_seeds012_approval.yaml`
- `docs/molhiv_pilot_seeds012_approval.md`
- `codes/tests/test_molhiv_runner.py`
- `docs/molhiv_protocol_audit.md`
- `docs/data_sources/ogbg_molhiv.json`
- `scripts/run_phase_d_molhiv_gpu.sh`
