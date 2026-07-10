# Data Sources

This directory records provenance for external experiment data used by the
experiment runners.

## EXP

The checked-in `codes/synthetic/data/EXP/EXP.txt` file is truncated and is
invalid for full EXP production runs. It can only be used for bounded smoke
runs before the malformed graph when `--allow_truncated_smoke` is set.

Full EXP reproduction uses the official GNN-RNI project-local checkout under
`datasets/sources/GNN-RNI` and the validated copy under
`datasets/validated/EXP/GRAPHSAT.txt`. The downloaded dataset is ignored by
Git and is not committed.

After validation, consecutive graph indices define the designated EXP pairs:
graph `2i` is paired with graph `2i+1`. The source commit, file size, SHA-256,
validation status, and pair protocol are recorded in `exp_gnn_rni.json`.
