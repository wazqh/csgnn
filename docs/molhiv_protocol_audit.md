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

- `preprocess_time_sec`: structural artifact construction/cache-load time.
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

## Pilot Controls

Pilot summaries use Student-t 95% intervals when at least two matched runs are
available and mark `small_sample_warning=True` for `n < 5`. One-run intervals
are recorded as undefined. Treatment-effect intervals and deltas must use
matched seed rows.

The strict `parameter_matched_base` is a neutral residual node adapter with no
PathMask or CCFeat inputs. For the Phase D GINE configuration, it is within 2%
of `full_cem_bfs_cc` parameter count and its parameters participate in the
forward/backward pass. It preserves the original molecular edges and uses only
original node and bond features.

Cache state is reported explicitly:

- `cache_state=cold`: all artifacts compiled in the run.
- `cache_state=warm`: all artifacts loaded from cache.
- `cache_state=mixed`: a mixture of hits and misses.

Cold preprocessing is reported separately from `train_time_sec`. Use
`--precompute_cache_only` to compile structural artifacts without training.

Convergence pilots are predefined and validation-driven. They use validation
learning curves, best-epoch distribution, training-loss behavior, runtime, and
parameter matching. Test scores are evaluated exactly once after restoring the
validation-best checkpoint and are not used for configuration selection.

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
