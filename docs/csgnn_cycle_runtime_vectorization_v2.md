# CSGNN cycle runtime vectorization V2

The production backend is `vectorized_cycle_segment_v2`. CPU collation validates V4 artifacts and constructs deterministic segment IDs for directed-to-undirected means, cycle-node sums, cycle-edge sums, and cycle incidence sums. These runtime-only tensors do not alter the structural cache identity.

The complete batch has one explicit device-transfer boundary. Production forward rejects mixed-device inputs and performs no pointer scans, digest checks, scalar range checks, or proportional Python cycle/edge loops. Full CPU validation remains available as an opt-in debug boundary.

The equations remain: directed mappings use mean; nodes and undirected edges within each canonical cycle use sum; cycle-token incidence uses sum; the length embedding is explicit; and the support mask is applied last. Unsupported-node deltas are exactly zero.

`legacy_cycle_reference_v1` is CPU test-only and is not a production-selectable backend. Diagnostic levels are `none`, `summary`, and `full`; ordinary batches use `none`, branch-activity checks may use `full` at the first training batch, and only predeclared epoch-summary points use `summary`.
