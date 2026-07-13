# CSGNN Neural Architecture Schema V1

## Classes

`CSGNNNeuralArchitectureSpecV1` records semantic model identity. `CSGNNGraphInputV4` represents one pre-encoded graph plus its V4 artifact. `CSGNNBatchV4` is the collated runtime batch. `GINEBaseBlockV1`, `GeodesicHopAdapterV1`, `CycleWitnessAdapterV1`, `CapacityMatchedLocalAdapterV1`, `CSGNNLayerV1`, and `CSGNNCoreV1` implement the core. `CSGNNCoreOutputV1` returns node embeddings, graph embeddings, and diagnostics.

## Tensor Shapes

`node_hidden` is floating `[N,H]`. `original_edge_index` is int64 `[2,E]`. `original_edge_hidden` is floating `[E,H]`. `graph_batch` is int64 `[N]`. Hop supports are int64 `[2,E_j]` for each `j=2..K`. Cycle incidence is int64 `[2,I]` with row 0 node id and row 1 cycle id.

## Dtypes

Node and edge hidden tensors must be floating point. Structural ids, pointers, edge indices, cycle nodes, cycle lengths, graph ids, and mapping indices must be int64.

## Offset Rules

During collation, node ids are offset by cumulative node count. Cycle ids are offset by cumulative cycle count. Undirected structural-edge ids are offset by cumulative undirected structural-edge count. Original directed-edge mapping indices are offset by cumulative directed-edge count. `graph_batch`, `node_ptr`, `original_directed_edge_ptr`, `graph_cycle_ptr`, and `graph_undirected_edge_ptr` define graph boundaries.

## Forward Equations

Base:

```text
edge_state = GINEConv_t(h_t, original_edge_index, original_edge_hidden)
base_next = BaseResidualBlock_t(h_t, edge_state)
```

Hop:

```text
raw_hop_message_j(v) = SUM_{u in S_j(v)} h_t(u)
hop_delta_j(v) = support_mask_j(v) * gate_{t,j} * LayerNorm(HopMLP_{t,j}(raw_hop_message_j(v)))
```

Cycle token:

```text
undirected_edge_hidden(q) = MEAN original_edge_hidden(e) for every directed e mapped to q
cycle_token_C = MLP(CONCAT(SUM NodeProjection(h_t(u)), SUM EdgeProjection(undirected_edge_hidden(q)), LengthEmbedding(|C|)))
cycle_delta(v) = cycle_support_mask(v) * cycle_gate_t * LayerNorm(CycleIncidenceMLP(SUM_{C containing v} cycle_token_C))
```

Fusion:

```text
h_{t+1} = base_next + enabled_path_delta + enabled_cycle_delta
```

Readout is global sum by default, with mean also supported. The graph representation is derived only from final node embeddings.

## Mask Ordering

Path and cycle support masks are applied after projection, bias, LayerNorm, and gate. This ordering prevents constant leakage and makes unsupported deltas bitwise exact zero.

## Identity Fields

The model identity includes schema version, implementation id/version, variant, hidden dimension, layer count, base MLP shape, activation, normalization, residual flag, dropout, path K, cycle R, branch equations, gate semantics, fusion rule, readout, and pre-encoded input flags.

The identity excludes optimizer, learning rate, batch size, dataset name, filesystem path, timestamp, hostname, aliases, and runtime telemetry.

## Diagnostic Fields

Diagnostics may report path and cycle deltas, support masks, delta norms, cycle token and incidence counts, undirected-edge mapping multiplicities, original directed-edge counts, consumed edge counts, variant, architecture identity hash, and structural semantic spec hashes. Diagnostics must not alter forward values.

## Failure Conditions

Validation fails closed on wrong feature dimension, missing original edge hidden features, V3 artifact, wrong compiler id/version, incomplete artifact, path K mismatch, cycle R mismatch, modified edge index digest, modified node count, topology digest mismatch, missing hop level, stored hop 1, missing cycle edge mapping, invalid cycle id, invalid undirected edge id, malformed incidence, missing or empty directed-edge mapping, out-of-range original directed-edge mapping, cross-graph hop support, cross-graph cycle incidence, and payload semantic hash mismatch.

No repair, fallback, implicit compilation, dataset load, cache build, CUDA invocation, optimizer step, or training loop is part of this schema.
