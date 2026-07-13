# CSGNN ZINC Cache Schema V2

## Full Cache Layout

The root is `cache/csgnn/prepared_v4/exact_hops_2_4__cc_witness_len3_6__incidence_edges_v4/<semantic_spec_sha256>/zinc12k_<dataset_source_digest>/`.

It contains `artifacts/{train,validation,test}/` and `manifests/{train_manifest.json,validation_manifest.json,test_manifest.json,collection_manifest.json}`.

## Artifact Fields

Each artifact is a V4 structural artifact with `schema`, `source_graph`, `semantic_spec`, `payload`, `statistics`, `telemetry`, and `integrity`. The ZINC wrapper adds dataset id, dataset source digest, split, local index, global index, edge-index digest, edge-attribute digest, and source graph digest.

## Split Manifests

Split manifests list every expected graph artifact for the split and record the graph identity, artifact path, payload hash, metadata hash, and completion flag.

## Collection Manifest

The collection manifest records dataset identity, structural identity, split counts, global ranges, artifact counts, missing/extra/duplicate/corrupt counts, byte accounting, aggregate structure statistics, creator commit/tree, build status, and collection integrity.

## Identity Rules

Dataset source digest changes collection identity. It does not change the structural semantic hash. Feature vocabulary changes adapter/model identity and does not change the structural semantic hash. Filesystem path is excluded from structural semantic identity.

## Hash Rules

Payload semantic hashes use canonical V4 payload descriptors. Metadata hashes cover schema, source graph, semantic spec, and statistics. Root content digests hash an external inventory of relative path, size, allocation, mtime, and SHA-256.

## Atomic Build

The builder refuses existing final roots and active sibling build roots. It builds under a sibling temporary root, validates artifacts, writes split manifests, writes the collection manifest last, fsyncs files and directories, and atomically renames the root.

## Write-Free Validation

Strict validation compares full inventories before and after validation. It writes audit outputs only outside the cache root.

## Failure Conditions

Validation fails on missing artifacts, duplicate graph identity, split mismatches, source digest mismatches, edge digest mismatches, semantic mismatches, hop 1, missing hop levels, out-of-range cycle lengths, malformed incidence or cycle-edge references, labels in artifacts, nonzero serialized CC support edges, corrupt hashes, and cache mutation during validation.
