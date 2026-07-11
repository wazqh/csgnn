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
- project-local CEM variant registry metadata.

## Phase D Files

Files added or modified:

- `codes/experiments/run_molhiv.py`
- `codes/tests/test_molhiv_runner.py`
- `docs/molhiv_protocol_audit.md`
- `docs/data_sources/ogbg_molhiv.json`
- `scripts/run_phase_d_molhiv_gpu.sh`
