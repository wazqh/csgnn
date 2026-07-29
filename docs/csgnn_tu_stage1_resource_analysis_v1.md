# CSGNN TU Stage 1 resource analysis v1

This stage derives two read-only analyses from the frozen TU Stage 0 evidence:

1. a paired comparison on the same first 43 completed graphs for Chordless
   versus Exact All-Cycle; and
2. representation-specific compact-storage accounting for those same graphs.

It does not enumerate another cycle, resume Exact All-Cycle preprocessing,
train a model, or invoke CUDA.

## Frozen input

The sole authority is
`configs/csgnn_tu_stage0_evidence_freeze_v1.json`. Before and after each
substage, the deep Stage 0 validator checks the freeze SHA, raw dataset files,
source pins, topology sequence, evidence manifests, and every completed
per-graph artifact.

The comparison uses the frozen
`exact_all_completed_graph_indices` in their original order. For every graph,
the Chordless and Exact All entries must have identical topology SHA, node
count, and simple-undirected edge count.

## Paired quantities

For each graph and metric, the ratio is

```text
Exact All value / Chordless value
```

The four metrics are cycle occurrences, node--cycle incidences, serialized
artifact bytes, and per-graph cycle-enumeration wall time. The wall-time
comparison does not mix in process startup or post-stop bookkeeping.

The summary reports totals, ratio of totals, per-graph ratio mean/median/max,
mean and median log-ratio, geometric ratios, and deterministic 20,000-resample
graph-cluster percentile intervals. Extreme-graph attribution is reported by
ratio, Exact-All magnitude, and absolute excess.

## Compact-storage accounting

Two explicit fixed-width layouts are reported:

- incidence COO: one 32-bit cycle index and one 32-bit node index per
  incidence;
- ordered-cycle CSR: 32-bit node indices, 32/64-bit cycle offsets selected by
  representable range, one byte per cycle length, and 32/64-bit graph
  pointers.

A bit-packed direct-payload reference is also reported using
`ceil(log2(num_nodes))` bits per node occurrence and two bits per cycle length.
These values deliberately exclude Python objects, allocators, checksums,
features, and container metadata. They are representation-specific direct
storage accounting, not an information-theoretic lower bound and not a claim
that the current cache format is optimal.

## Audit checkpoint semantics

Each substage writes its own completion receipt and self-audit. A pass permits
automatic continuation. The implementation fails closed on changed frozen
evidence, a topology mismatch, non-finite or empty values, missing or
non-identical outputs, a non-passing test receipt, or an unexpected tracked
worktree mutation.

Existing non-identical outputs are never overwritten. An identical rerun is
idempotent.

## Formal command

Run the repository tests first, then pass the observed count to the formal
command:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_resource_analysis_v1.py \
  --test-command "PYTHONPATH=/data3/qhu/CSGNN/codes /data3/qhu/csgnn-venv/bin/python codes/tests/run_tests.py" \
  --tests-run <N> \
  --tests-passed <N>
```

Formal outputs are under
`results/tu_stage1/stage0_resource_analysis/`.
