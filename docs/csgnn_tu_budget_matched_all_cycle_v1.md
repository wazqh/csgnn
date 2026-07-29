# CSGNN TUD Budget-Matched All-Cycle v1

## Scope

This control compares the completed `CSGNN-Full` chordless model with an
otherwise identical model whose cycle tokens are selected from bounded
undirected simple cycles. It is explicitly named **Budget-Matched
All-Cycle**. It is not Exact All-Cycle and must not be reported as such.

Exact All-Cycle preprocessing at `R=6` for IMDB-BINARY and IMDB-MULTI
remains frozen at the Stage 0 application-level resource stop. This
pipeline never resumes that branch.

## Selection contract

For every graph:

1. read the audited chordless cycle count as the fixed token budget;
2. include the complete chordless set in the candidate pool;
3. stream canonical bounded simple-cycle candidates separately for each
   length from 3 through 6 with a deterministic DFS state budget;
4. rank candidates with SHA-256 using the fixed sampling seed `271828`;
5. select exactly the same total number of cycle tokens as Chordless.

The candidate pool is length-stratified, but the selected length histogram
is not forced to equal the chordless histogram. Node--cycle incidence
counts can therefore differ and are reported as a measured cost rather
than claimed as matched. Labels, validation results, and test results are
forbidden inputs to selection.

The deterministic DFS state budget is part of the sampling algorithm. It
is not an assertion that the candidate stream exhaustively enumerates all
simple cycles. Records expose the stream termination reason and therefore
cannot be mistaken for exact enumeration.

## Frozen comparison identity

The pipeline binds:

- the Stage 1 v2 protocol and completed training self-audit;
- the deterministic 10-fold split artifact;
- both complete chordless cache manifests;
- the frozen Stage 0 Exact All-Cycle failure evidence;
- the source, protocol, cache, split, and run hashes.

The neural architecture, initialization convention, optimizer, batch
size, checkpoint rule, and test-once rule are inherited unchanged from
Stage 1 v2. The comparison reuses the completed `CSGNN-Full` fold/seed
results read-only and trains only `CSGNN-BudgetMatchedAll`.

## Gates and automatic continuation

Stages are audit checkpoints:

```text
CPU tests
  -> budget-matched cache build and audit
  -> one-batch GPU smoke
  -> two-dataset one-fold smoke
  -> test-leakage audit
  -> 10-fold seed-0 training
  -> paired aggregation
```

After a valid receipt and self-audit, the pipeline continues
automatically. It fails closed on frozen evidence mutation, identity
mismatch, nonzero return code, missing artifact, NaN/Inf, test leakage,
automatic retry/resume/seed replacement, unexpected tracked-worktree
mutation, or application resource-gate violation.

## Commands

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_budget_matched_all_cycle_v1.py audit-cpu-gate

CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/run_tu_budget_matched_all_cycle_v1.py pipeline
```

The CPU-gate receipt is written only after both the targeted control tests
and the whole-repository regression suite pass.

## Interpretation boundary

This control can assess whether a general simple-cycle selection with the
same per-graph token budget changes predictive performance relative to
chordless selection. It cannot establish that Chordless matches the
predictive performance of Exact All-Cycle on IMDB.

The complete evidence chain is:

- exact Full-Chordless versus Full-All-Cycle on ZINC, where their support
  sizes are almost identical;
- Exact All-Cycle preprocessing feasibility versus Chordless support size
  on IMDB Stage 0;
- Full-Chordless versus Budget-Matched All-Cycle predictive performance
  on IMDB under exactly matched per-graph cycle-token budgets.
