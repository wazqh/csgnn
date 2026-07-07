from __future__ import annotations

import random
from collections import defaultdict


def random_split_indices(n: int, seed: int, ratios=(0.8, 0.1, 0.1)) -> tuple[list[int], list[int], list[int]]:
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    train_end = int(ratios[0] * n)
    valid_end = train_end + int(ratios[1] * n)
    return indices[:train_end], indices[train_end:valid_end], indices[valid_end:]


def scaffold_split_indices(smiles: list[str], seed: int = 0) -> tuple[list[int], list[int], list[int]]:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except Exception as exc:
        raise RuntimeError("RDKit Murcko scaffold split is unavailable") from exc
    scaffold_to_indices = defaultdict(list)
    for idx, value in enumerate(smiles):
        mol = Chem.MolFromSmiles(value)
        scaffold = value if mol is None else MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffold_to_indices[scaffold].append(idx)
    groups = sorted(scaffold_to_indices.values(), key=lambda item: (len(item), item[0]), reverse=True)
    indices = [idx for group in groups for idx in group]
    train_end = int(0.8 * len(indices))
    valid_end = int(0.9 * len(indices))
    return indices[:train_end], indices[train_end:valid_end], indices[valid_end:]
