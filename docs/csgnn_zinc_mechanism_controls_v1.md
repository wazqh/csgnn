# ZINC mechanism controls V1

## Scope

This experiment package separates the structural value of bounded induced-cycle
support from two alternative explanations:

1. additional trainable capacity in Full; and
2. a static node-level encoding of precomputed cycle statistics.

It also defines a descriptive posthoc analysis of the already completed P and
Full test predictions by cycle complexity. Pairwise cycle co-membership is
explicitly deferred and is not part of V1.

The exact machine-readable contract is
`configs/csgnn_zinc_mechanism_controls_v1.yaml`. The accepted ZINC-12K dataset,
the existing K=4/R=6 structural cache, the four-layer 64-dimensional backbone,
the optimizer, early stopping, and minimum-validation-MAE checkpoint rule are
frozen to the completed scientific-recovery study.

## Controls

| Model | Trainable parameters | Cycle information | Structural interaction |
|---|---:|---|---|
| P | 273,165 | none | exact-hop geodesic channel |
| P-Wide | 505,365 | none | exact-hop geodesic channel |
| P + StaticCycleCount | 290,573 | per-node counts for lengths 3, 4, 5, 6 | one input-time embedding only |
| Full | 506,129 | independent induced-cycle witnesses | layerwise node-cycle incidence interaction |

P-Wide preserves hidden dimension 64 and four message-passing layers. Only each
hop-specific path MLP is widened from 128 to 278 hidden units. Its difference
from Full is 764 parameters, or 0.151%, and it has no cycle adapter, static
cycle input, cycle token, or other cycle-derived feature.

StaticCycleCount obtains, for each node,

`[indcyc_3(v), indcyc_4(v), indcyc_5(v), indcyc_6(v)]`

directly from the existing batched cycle-incidence payload. It performs no new
cycle enumeration. The four counts pass through a 4->128->64 MLP with
LayerNorm. The resulting 64-dimensional embedding is concatenated with the
initial 64-dimensional encoded node state and fused by a 128->64 block exactly
once before the first unchanged P layer. It has no independent cycle tokens and
no dynamic cycle channel.

## Execution and decision boundary

The initial validation-only matrix is P-Wide and StaticCycleCount for seeds
0--4. Training never constructs a test loader. Both controls use Adam, learning
rate 0.001, batch size 128, at most 300 epochs, patience 50, L1 loss, and the
same best-checkpoint rule as Full.

P-Wide seeds 5--9 are conditional. Expansion is authorized only when all five
initial deltas

`validation_MAE(P-Wide, seed) - validation_MAE(Full, seed)`

are strictly positive. The conditional runner revalidates all five completion
records and recomputes the gate; a standalone Boolean receipt is insufficient.

The launcher exposes separate phases:

```text
scripts/run_zinc_mechanism_controls_v1.sh preflight
scripts/run_zinc_mechanism_controls_v1.sh cpu-smoke
scripts/run_zinc_mechanism_controls_v1.sh p-wide-five
scripts/run_zinc_mechanism_controls_v1.sh p-wide-expansion
scripts/run_zinc_mechanism_controls_v1.sh static-five
scripts/run_zinc_mechanism_controls_v1.sh analyze-buckets
```

Production phases require the exact committed HEAD/tree through
`CSGNN_MECHANISM_EXPECTED_HEAD` and `CSGNN_MECHANISM_EXPECTED_TREE`, a clean
worktree, the accepted cache digest, an idle physical GPU 0 with at least
30,000 MiB free, and logical device `cuda:0`. Runs are sequential, have no
automatic retry or resume, and reject partial roots for manual audit.

## Posthoc cycle buckets

For the existing P and Full validation-selected checkpoints at seeds 0--4, the
analysis explicitly re-exports all 1,000 test predictions and computes

`delta_i = |prediction_P,i - y_i| - |prediction_Full,i - y_i|`.

Positive values mean Full has lower absolute error. Molecules are assigned to:

- Acyclic: zero bounded induced-cycle witnesses;
- Single-cycle: exactly one witness;
- Multi-cycle: multiple witnesses with no shared node; or
- Overlapping-cycle: at least one node belongs to multiple witnesses.

The export also records total witness count, maximum witness length, mean node
participation, the number of multiply participating nodes, and total
incidences. It reads only existing cache/checkpoint payloads and writes to a
separate analysis root. Before and after inventories hash every source result
and checkpoint file; any source mutation aborts the analysis.

The target mechanistic pattern is:

`delta_overlapping > delta_multi > delta_single > delta_acyclic approximately 0`.

The ordering is descriptive evidence, not a checkpoint-selection criterion.

## Interpretation

- Full consistently better than P-Wide weakens a simple capacity explanation.
- Full close to P-Wide indicates that much of the gain may be capacity-driven.
- P-Wide better than Full substantially weakens the mechanism claim unless a
  separate resource or generalization advantage is demonstrated.
- Full better than StaticCycleCount supports value beyond precomputed node
  statistics: cycle identity, cycle-level aggregation, and repeated
  node-cycle interaction.
- Full close to StaticCycleCount supports a more limited static structural
  encoding claim.
- StaticCycleCount better than Full suggests excess dynamic complexity or
  optimization instability.

The planned paper sentence is:

> To separate structural support from additional capacity, we widen the
> geodesic-only model to match the parameter count of Full while preserving
> identical non-cycle support.

No numerical conclusion is entered here until the corresponding immutable
completion and aggregation artifacts pass validation.
