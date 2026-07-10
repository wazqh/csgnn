# MolHIV Molecular Environment

## ABI Repair

The MolHIV runner depends on RDKit through OGB molecular utilities. The
previous local environment combined:

- NumPy 2.4.4
- rdkit-pypi 2022.9.5

That installed RDKit binary emitted `_ARRAY_API not found` and the warning that
a module compiled using the NumPy 1.x ABI cannot run under NumPy 2.4.4. Imports
could continue after the warning, so the MolHIV runner now treats this as a hard
preflight failure.

The selected repair path was the minimal one:

- keep RDKit unchanged;
- downgrade only NumPy to 1.26.4;
- keep OGB, PyTorch, PyG, pandas, scipy, and scikit-learn unchanged.

This documents only the installed `rdkit-pypi==2022.9.5` binary in this
environment. It is not a claim that all RDKit builds are incompatible with
NumPy 2.

## Current Constraint

Use `environment/molhiv-constraints.txt` for MolHIV runs:

```text
numpy==1.26.4
rdkit-pypi==2022.9.5
ogb==1.3.6
```

Do not upgrade NumPy independently without rerunning:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
/data3/qhu/csgnn-venv/bin/python \
  codes/scripts/check_molecular_environment.py --strict
```

## Validation

After the repair:

- `pip check` reported no broken requirements.
- RDKit imported without ABI warnings.
- Benzene and aspirin parsed and round-tripped through RDKit SMILES.
- OGB, PyTorch, PyG, pandas, scipy, and scikit-learn imported.
- The processed `ogbg-molhiv` dataset loaded through the project loader with
  41,127 graphs and official split sizes 32,901 / 4,113 / 4,113.

The raw OGB `PygGraphPropPredDataset` constructor can fail under PyTorch 2.6
because `torch.load` defaults to `weights_only=True`. The project MolHIV loader
temporarily passes `weights_only=False` for the trusted local OGB processed file.

## Rollback

A rollback wheel for the original NumPy version is stored under:

```text
/data3/qhu/CSGNN/cache/environment_wheels/
```

To roll back only if needed:

```bash
/data3/qhu/csgnn-venv/bin/python -m pip install \
  --no-cache-dir \
  --force-reinstall \
  numpy==2.4.4
```

After rollback, rerun the strict molecular preflight before using MolHIV.
