# CSGNN TUD Stage 0 Evidence Freeze V1

## Scope

This freeze is the immutable input boundary for the TUD Stage 1 work. It pins
the completed Chordless profile evidence and the resource-stopped Exact
All-Cycle evidence for IMDB-BINARY and IMDB-MULTI. It does not authorize
additional Exact All-Cycle preprocessing, model training, CUDA execution,
split generation, compact-storage analysis, or paper modification.

The semantic freeze is
`configs/csgnn_tu_stage0_evidence_freeze_v1.json`. It binds:

- the historical Git commit and tree plus external hashes for the untracked
  Stage 0 sources;
- the three raw TU files for each dataset by byte size and SHA256;
- the dataset/runtime versions recorded by the Stage 0 manifests;
- the Stage 0 preprocessing algorithm, simple-undirected topology projection,
  `R=6`, cycle occurrence definition, and rotation/reversal
  canonicalization;
- the fixed application-level resource thresholds and their observation rule;
- all 100 selected graph indices and their ordered topology digest;
- the 43 completed Exact All-Cycle graph indices and their ordered topology
  digest;
- both complete Chordless manifests, both Exact All-Cycle progress records,
  their internal identities, exact metrics, and exact stop records;
- the previously derived Stage 0 JSON and CSV audit.

## Resource-stop wording

Use exactly:

> Exact all-cycle preprocessing was stopped by a preregistered
> application-level resource threshold after the current graph completed.

Do not describe this evidence as `OOM`, `out of memory`, a `crash`, or proof
that all-cycle enumeration is impossible in general. The 6 GiB RSS threshold
was application-observed rather than an operating-system hard limit. A
post-enumeration materialization peak can therefore first be observed at the
start of the next graph, while the completed current-graph artifact remains
preserved.

## Validation

The deep validation hashes every completed graph artifact:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
/data3/qhu/csgnn-venv/bin/python \
codes/scripts/validate_tu_stage0_evidence_freeze_v1.py
```

It writes only
`results/tu_stage1/stage0_freeze_audit.json`. The validator never loads a
model, invokes CUDA, trains, repairs a cache, resumes enumeration, or writes
under the Stage 0 evidence roots.

For a read-only check that skips the large per-graph artifact byte hashes:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
/data3/qhu/csgnn-venv/bin/python \
codes/scripts/validate_tu_stage0_evidence_freeze_v1.py \
  --fast --no-write
```

The first-43 paired time analysis and compact-storage lower bound are a
separate next phase and are not part of this freeze.
