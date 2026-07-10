# Legacy Synthetic Parity Audit

This audit compares the old `codes/synthetic/main.py` isomorphism path against the Phase C `run_synthetic.py --protocol legacy_neural` wrapper.

Parity target:
- seed 0
- epsilon 1e-5
- all-one node features
- float64 default dtype for isomorphism
- same `CSGNN` class
- same graph readout with `predict=False`
- model constructed before `torch.manual_seed(seed)` and `model.reset_parameters()`, matching old `main_iso`
- `model.eval()` and `torch.no_grad()`

Datasets:
- EXP: first 2 designated pairs
- GRAPH8C: first 64 graphs
- SR25: first 5 graphs

The parity CSV is written to `results/synthetic_phase_c/parity/legacy_synthetic_parity.csv`.

Compatibility note:
The original EXP loader assigns `np.ones((1))` into a scalar NumPy adjacency entry. With the current environment this can raise a scalar-conversion `ValueError`. The parity auditor does not edit the original loader; when that compatibility failure occurs, it uses the same graph order and all-one feature semantics through the shared `CSDataset` path.

SR25 interpretation:
If both OLD and NEW fail all first-five SR25 pairs at epsilon 1e-5, the smoke failure is not a wrapper mismatch. It reflects either the selected first-five graphs/configuration or a broader legacy reproduction issue; the protocol must not be changed to force agreement with the earlier paper claim.
