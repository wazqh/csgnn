# CSGNN TU Stage 1 deterministic split v1

This stage creates the single split artifact shared by every E/P/C/Full run
and every initialization seed on IMDB-BINARY and IMDB-MULTI.

It does not use scikit-learn's version-dependent shuffle implementation.
Within each canonical class, graph indices are ranked by a domain-separated
SHA-256 digest. The ranked list is assigned round-robin to ten outer test
folds. Within each outer-training class, a fold-specific SHA-256 ranking takes
exactly one tenth for validation. Serialized train, validation, and test
indices are sorted by graph index.

With the frozen balanced IMDB datasets, every fold is exactly:

| Dataset | Train | Validation | Test | Per-class train/validation/test |
| --- | ---: | ---: | ---: | --- |
| IMDB-BINARY | 810 | 90 | 100 | 405 / 45 / 50 |
| IMDB-MULTI | 1215 | 135 | 150 | 405 / 45 / 50 |

Every graph occurs in exactly one outer test fold. Folds are never regenerated
by variant or initialization seed.

## Source and topology audit

The split builder reads only the already-present TU raw files. Downloading is
forbidden. It reconstructs graph-local directed edges from `A.txt` and
`graph_indicator.txt`, then applies the same simple-undirected, no-self-loop
projection used by Stage 0.

Before accepting the split, both frozen topology checks must match:

- the 100-graph Stage 0 profile sequence; and
- the first 43 Exact-All completed graphs.

The artifact additionally binds a full-dataset topology-record digest, raw and
canonical label digests, class mapping, and the three Stage 0 raw-file hashes
for each dataset.

IMDB-BINARY maps raw labels `0,1` to canonical `0,1`; IMDB-MULTI maps raw
labels `1,2,3` to canonical `0,1,2`. The raw datasets contain no node or edge
attribute/label files, which is recorded explicitly rather than silently
inventing an input feature schema at the split stage.

## Test firewall

The artifact declares test access forbidden before validation-best checkpoint
freeze. Test metrics cannot participate in checkpoint selection. The runner
must enforce this dynamically and evaluate the test fold exactly once only
after the selected checkpoint is frozen.

## Audit checkpoint

The builder verifies both resource-analysis self-audits, deep-validates frozen
Stage 0 before and after generation, checks the tracked worktree, writes a
completion receipt, recomputes the complete split from raw files, and writes a
self-audit. A valid self-audit permits automatic continuation.

Existing non-identical split artifacts are never overwritten.

## Formal command

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/build_tu_stage1_split_v1.py \
  --test-command "PYTHONPATH=/data3/qhu/CSGNN/codes /data3/qhu/csgnn-venv/bin/python codes/tests/run_tests.py" \
  --tests-run <N> \
  --tests-passed <N>
```

The formal artifact, receipt, and self-audit are written under
`results/tu_stage1/splits/`.
