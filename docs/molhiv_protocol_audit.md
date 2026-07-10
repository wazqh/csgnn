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
