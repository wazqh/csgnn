# CSGNN TUD Stage 1 training protocol v1

This protocol implements the automatically continuing, fail-closed TUD
Stage 1 pipeline. Stage boundaries are audit checkpoints rather than
mandatory human-approval stops.

The pipeline never invokes or resumes Exact All-Cycle preprocessing. It
compiles one shared chordless V4 structural cache at `K=4, R=6`, then
trains the following channel ablations on the frozen deterministic
10-fold split:

| Public variant | Neural-core variant | Edge | Geodesic | Chordless cycle |
| --- | --- | ---: | ---: | ---: |
| CSGNN-E | `base_gine` | yes | no | no |
| CSGNN-P | `hop_gine_geodesic` | yes | yes | no |
| CSGNN-C | `cc_witness_gine` | yes | no | yes |
| CSGNN-Full | `full_csgnn_geodesic_cc` | yes | yes | yes |

IMDB-BINARY and IMDB-MULTI have no supplied node or edge attributes.
Every variant therefore receives the same label-free inputs:
`[1, log1p(simple-undirected-degree)]` per node and constant `1` per
directed edge. Encoders, hidden width, layer count, readout, classifier,
optimizer, batch size, checkpoint rule, and stopping rule are shared.

The full protocol is frozen in
`configs/csgnn_tu_stage1_training_v1.json`. The primary matrix is
10 folds and initialization seeds 0, 1, and 2. A preregistered timing
gate uses the measured one-fold smoke epoch times to select the stated
minimum matrix (seed 0 on every fold and variant) only when the
maximum-epoch projection for the recommended matrix exceeds 36 hours.
The selected tier is written before full training starts. Seeds are
never replaced.

Run commands:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_v1.py build-cache

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_v1.py gpu-smoke

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_v1.py one-fold-smoke

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_v1.py full-training

PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_v1.py aggregate
```

Each completed run freezes its validation-selected checkpoint before a
test target can be accessed. It then records a non-resumable test-start
marker and exactly one test inference. Existing partial runs fail
closed. Existing complete runs may only be reused after every recorded
artifact digest, semantic run identity, return code, and test count is
validated.

The pipeline stops on frozen-input mutation, topology/split/cache
identity mismatch, dirty tracked worktree, non-finite values, runtime
failure, test leakage, test-count mismatch, resource-gate violation, or
missing/mutated artifacts. It does not retry, resume, or substitute a
seed.
