# MolHIV Recovery2 Idempotence Evidence

The Recovery2 postprocessed-v2 semantic content had already passed read-only
content validation: three run rows, three model identities, three summary rows,
two aggregate paired-effect rows, two seed-diagnostic rows, precise CC
metadata, skip-count semantics, and unchanged original execution artifacts.

Final acceptance still failed because the v2 bundle did not durably record two
facts:

1. A byte-identical second-pass regeneration of the semantic outputs.
2. An internal content-hash index for the nine semantic v2 files.

## Verification Method

`codes/scripts/verify_molhiv_recovery2_postprocessor_idempotence.py` validates
the immutable execution bundle, validates the existing v2 semantic outputs, and
regenerates the complete semantic v2 bundle into a temporary root. It then
compares each regenerated file against the existing file by bytes. JSON key
order differences are not accepted as equivalent; the producer must emit
canonical JSON serialization.

The temporary regeneration root is removed after verification. Existing v2
semantic files are never overwritten by the verifier.

## Hash Index

`postprocessor_generation_evidence_v2.json` is the durable internal hash index
for the nine semantic outputs. It records each file in sorted order with:

- relative path
- size in bytes
- SHA-256
- row count for CSV files
- unique-key count for CSV files
- duplicate-row count

The semantic bundle digest hashes only `relative_path`, `size_bytes`, and
`sha256` for those nine files in sorted order. The evidence manifest is excluded
from its own semantic bundle digest.

## Atomic Writes

Semantic output and evidence writes use a temporary file in the destination
filesystem, flush, fsync where supported, and `os.replace`. Existing
nonidentical outputs fail closed instead of being overwritten.

## Scope

This evidence does not retrain, recompute metrics, load OGB, construct a model,
or invoke CUDA. It documents deterministic regeneration and current output
identity only.

Pilot/final/general GPU execution remains unapproved unless the final
acceptance validator passes, and passing final acceptance still leaves the
approval flags false.
