# CSGNN AAAI Supplementary Experiment Record

This directory is the submission-facing, English-language export of the immutable
current-realization experimental evidence. It does not replace, rewrite, or modify
any experiment result, checkpoint, cache, or log.

## Contents

- `csgnn_supplement.pdf`: compiled supplementary document.
- `csgnn_supplement.tex`: hand-written explanatory source.
- `generated_tables.tex`: numeric tables generated from accepted result summaries.
- `data/experiment_summary.json`: machine-readable aggregate results, costs, scope,
  and interpretation.
- `data/per_seed_results.csv`: every reported per-seed validation or test value.
- `data/run_inventory.csv`: canonical run/split inventory with completion,
  checkpoint, source, protocol, and test-once identities.
- `data/provenance_manifest.json`: SHA-256 manifest of every input consumed by the
  exporter and every generated data product.
- `source_manifest.sha256`: line-oriented SHA-256 manifest for source evidence and
  package files.
- `figures/naphthalene_chordless.pdf` and `.svg`: molecular witness case study.

## Rebuild and verify

From the repository root:

```bash
/data3/qhu/csgnn-venv/bin/python \
  codes/scripts/export_csgnn_aaai_supplement_v1.py

cd supplementary/aaai
latexmk -pdf -interaction=nonstopmode -halt-on-error csgnn_supplement.tex
cd ../..

/data3/qhu/csgnn-venv/bin/python \
  codes/scripts/export_csgnn_aaai_supplement_v1.py

/data3/qhu/csgnn-venv/bin/python \
  codes/scripts/export_csgnn_aaai_supplement_v1.py --verify
```

The second export leaves all numeric products unchanged and adds the compiled PDF
hash to `source_manifest.sha256`.

The exporter validates 56 unique neural runs and 97 split records: 56 validation
records and 41 one-time test records. It opens accepted aggregate test summaries,
but never opens a raw `test_result.json` file and never uses test metrics for a
validation decision.

## Scope and claim discipline

- ZINC-12K reports P versus Full over ten paired validation seeds and ten frozen,
  one-time test evaluations.
- E versus C and Full-Shuffled versus Full are validation-only controls.
- Full-All-Cycle versus Full has five paired validation and one-time test seeds.
- MolHIV has five paired P/Full validation and one-time test seeds. The current
  realization does not show a statistically reliable test advantage.
- MolPCBA has three paired P/Full validation and one-time test seeds. Its small
  positive mean Full-minus-P deltas and two-of-three wins are descriptive evidence,
  not a significance claim.
- Runtime values are observational shared-machine telemetry. They are not presented
  as isolated hardware microbenchmarks.
- C denotes the edge-cycle variant, not a cycle-only model.
- Chordless-cycle selection prunes auxiliary witnesses, never chemical bonds.

The package makes no empirical claim for external SPD-KGNN, KP-GNN, or modern
cycle-aware baselines that were not run in the current realization. It also makes no
full neural SR25 production claim.
