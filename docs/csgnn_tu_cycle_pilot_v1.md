# IMDB Chordless-vs-All Cycle Pilot V1

## Scope

This protocol implements Stage 0 only: CPU enumeration, separate serialized
caches, resource profiling, and a paired summary for IMDB-BINARY and
IMDB-MULTI. It does not implement the currently absent TU training backend,
does not call CUDA, and does not authorize Stage 1 automatically.

The controlled structural treatment is `cycle_mode`:

- `none`: no cycle objects (implemented as an interface value, not profiled in
  the Stage 0 matrix);
- `chordless`: canonical induced cycles of length 3 through `R`;
- `all`: canonical simple cycles of length 3 through the same `R`.

Both nonempty modes use the same simple-undirected topology projection and the
same lexicographically minimum rotation/reversal canonicalization. One
occurrence is one canonical node cycle. Original graph edges are not modified.
Enumeration uses NetworkX's bounded undirected `chordless_cycles` and
`simple_cycles` generators, followed by the shared canonicalization. The
NetworkX version is part of the cache request identity.

## Frozen Stage 0 settings

- datasets: `IMDB-BINARY`, `IMDB-MULTI`;
- `R=6`;
- profile size: 100 graphs; structurally extreme graphs under node count,
  undirected edge count, maximum degree, wedge count, and density are forced
  into the sample, with the remaining indices selected uniformly without
  replacement using fixed seed `20260728`; the exact indices are stored in
  every manifest;
- maximum wall time: 21,600 seconds per dataset and cycle mode;
- maximum process peak RSS: a fixed 6 GiB on every arm; a launch is rejected
  if that fixed cap would exceed 80% of current `MemAvailable`;
- maximum serialized graph artifacts: the smaller of 100 GiB and 10% of
  available disk at launch.

Each graph is serialized independently. `progress.json` and `events.jsonl`
remain usable evidence if a resource limit stops the run. `manifest.json` is
written only after every requested graph is complete. Chordless and all-cycle
caches live under different roots.

The ignored root `cache/csgnn/tu_cycle_pilot_v1_r6/` records an interrupted
diagnostic attempt that used a non-output-sensitive generic DFS. The ignored
root `cache/csgnn/tu_cycle_pilot_v1_nx36_r6/` contains an early NetworkX
profile produced before partial-graph resource telemetry and fixed cross-arm
limits were frozen. Neither is a positive baseline or eligible for resume into
the final NetworkX-backed cache identity.

## Commands

Use the project environment:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
/data3/qhu/csgnn-venv/bin/python \
codes/experiments/run_tu_cycle_pilot_v1.py build \
  --scope profile --dataset IMDB-BINARY --cycle-mode chordless
```

Repeat for `all`, then for `IMDB-MULTI`. A stopped partial run can be continued
only with the explicit `--resume` flag.

After all four caches complete:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
/data3/qhu/csgnn-venv/bin/python \
codes/experiments/run_tu_cycle_pilot_v1.py summarize --scope profile
```

The paired CSV and JSON are written to
`results/tu_cycle_pilot_v1_r6/stage0/profile/`. They report cycle occurrences,
node-cycle incidences, wall time, process peak RSS, serialized graph-artifact
bytes, per-graph maxima, linear full-dataset estimates, and the predeclared
full-All resource gate.

`--scope full` is a separate explicit command. It should be run only after the
four profile manifests have been summarized and the full-All gate is true.

## Stage 1 boundary

`codes/experiments/run_tu.py` remains an explicit stub in this checkout, so no
claim is made that the training smoke or paired folds are runnable. Stage 1
requires a separately reviewed TU loader/split/model/training implementation
that consumes these cycle artifacts without changing the two Full variants
except for `cycle_mode`.
