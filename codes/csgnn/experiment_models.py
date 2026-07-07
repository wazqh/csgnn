from __future__ import annotations


IMPLEMENTED_BASE_MODELS = {"GCN", "GAT", "GIN", "GraphSAGE"}
UNIMPLEMENTED_BASELINES = {"GPS", "GT", "GEN", "GatedGCN", "DGCNN", "DiffPool", "ECC", "PathNN", "CY2C-GCN", "KAGNN", "CIN", "GSN", "CWN", "PAIN"}


def require_supported_model(model: str) -> None:
    if model in UNIMPLEMENTED_BASELINES:
        raise NotImplementedError(f"{model} baseline is declared but not implemented yet.")
