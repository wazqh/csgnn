# CSGNN TUD Stage 1 cache-harness repair v2

V1 stopped correctly after IMDB-BINARY graph 121 because graph 122
exceeded the preregistered 50,000,000-state limit of the original V4
cycle enumerator. The failed cache root, its 122 completed graph
artifacts, progress file, cache failure receipt, and CLI failure receipt
are immutable v1 evidence. V2 never resumes or mutates that root.

The failure was caused by late chord rejection in the original
enumeration harness, not by the number of emitted chordless cycles.
Graph 122 has 65 nodes, 654 simple-undirected edges, and 3,615
chordless cycles up to length six. The v1 enumerator reached
50,000,001 search states before completing it.

V2 changes only the cache enumeration harness:

- production enumeration uses NetworkX 3.6.1
  `chordless_cycles(..., length_bound=6)`;
- every cycle is canonicalized by the existing V4 rotation/reversal
  rule;
- an independent chord-pruned DFS enumerates the complete cycle set
  for every graph before publication;
- the two sorted canonical cycle sets must be exactly equal;
- the verifier is bounded at 5,000,000 states and 600 seconds per
  graph;
- V4 exact-hop, payload, incidence, undirected-edge mapping, semantic
  hash, validation, and neural-core behavior are unchanged.

Before implementation, a read-only full-dataset comparison found zero
mismatches across all 2,500 graphs. The maximum verifier state counts
were 1,366,963 on IMDB-BINARY and 831,592 on IMDB-MULTI. V2 also
matches the exact published v1 cycle payload for every one of the 122
completed prefix graphs.

V2 writes to:

```text
cache/csgnn/tu_stage1_v4_k4_r6_nxverified_v2
results/tu_stage1/v2
checkpoints/tu_stage1_v2
logs/tu_stage1_v2
```

The failed v1 root remains:

```text
cache/csgnn/tu_stage1_v4_k4_r6/IMDB-BINARY
```

Execution remains sequential and fail-closed:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_v2.py build-cache

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_stage1_v2.py gpu-smoke
```

Exact All-Cycle is not reachable from this protocol. No threshold is
raised and no v1 partial cache is reused.
