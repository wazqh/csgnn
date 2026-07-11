# MolHIV Settings Lock Audit

Generated: 2026-07-12
Branch: `audit/molhiv-settings-lock`
Parent commit: `4012451 Complete MolHIV runner semantic-contract repair`

## 1. Scope and evidence hierarchy

This audit locks experiment-setting claims for MolHIV without changing model, training, cache, checkpoint, or summary implementation. No full V3 cache build, dataset load, CUDA invocation, epoch, or performance run is approved by this document.

Evidence classes, in descending authority:

1. `executed_artifact`: raw run CSV, checkpoint, runtime config, log, manifest, recorded command, or completed result metadata.
2. `executable_code`: a complete code path that can execute the claimed semantics.
3. `paper_text`: a setting explicitly stated in paper text, without recovered execution artifact.
4. `placeholder_or_stub`: parser, name, script mode, TODO, unimplemented backend, or registry entry.
5. `related_dataset_code`: runnable code for another dataset, such as ZINC or synthetic.
6. `inference`: plausible reconstruction with no direct historical evidence.

`executed_artifact` is the only class that can prove a reported run used a setting. `executable_code` proves possible implementation only. `paper_text` proves the written claim only. Placeholders, ZINC code, and inferred values do not establish MolHIV historical execution settings.

## 2. Repository refs and history inspected

Inspected local heads, remote refs, and tags included `main`, `exp-infra-v2`, `path-backend-pilot`, `exp-structural-sanity`, `exp-synthetic-full`, `molhiv-d2-controls-recovery`, `exp-molhiv`, `fix/molhiv-runner-semantic-contracts`, and `audit/molhiv-settings-lock`, plus the current tags.

Searches covered MolHIV names, OGB names, reported result numbers, GIN/GINE/GENConv/CSGNN symbols, AtomEncoder/BondEncoder, virtual node/LSTM, training hyperparameters, Feature_i and cycle features, path-first/cycle-first text, k/radius terms, split protocol terms, checkpoint/test metadata, and seed/best-epoch fields.

Key pickaxe result: `75.58`, `78.52`, and `82.22` were not recovered as historical MolHIV raw run artifacts. Their in-repo appearances are later audit/prose records or unrelated non-MolHIV data.

## 3. Dataset/split findings

Historical paper claim: MolHIV dataset is named, but the exact dataset release, checksum/provenance, split sizes, and executed split implementation for 82.22 remain unresolved. Paper language combining TU 10-fold cross-validation context and predefined split language is ambiguous for MolHIV absent execution evidence.

Current verified runner: `ogbg-molhiv`, OGB 1.3.6 provenance, official OGB split, official evaluator, 41,127 graphs, split sizes 32,901/4,113/4,113, one task, binary graph classification, ROC-AUC, and NaN label masking are established by executable code and current executed artifacts.

Future non-exact reconstruction: uses the same current official OGB split/evaluator protocol. This is a corrected future protocol, not evidence for 82.22.

## 4. Architecture findings

Historical Simple GNN: not recovered as executed MolHIV code. The paper text says GIN; current base is GINE and cannot be equated to the historical row by score proximity.

Historical CSGNN without CS: underdetermined. Generic CSGNN code exists in other paths, but no MolHIV execution artifact links it to the paper row.

Historical CSGNN final: no exact MolHIV architecture, checkpoint, runtime config, or command was recovered.

Current historical double-hop: GINE with OGB AtomEncoder/BondEncoder, three GINEConv layers, global mean pooling, hidden dimension 64, dropout 0, and post-backbone PathMask/CC adapters for `full_cem_bfs_cc`.

Corrected Full CEM: GINE with original one-hop GINE only, extra PathMask hops 2..3, mean aggregation, LayerNorm, path gate, binary plus log1p count CC bins 3..6, CC normalization/gate, and V3 cache identity.

R11 reconstruction: explicitly GINE, not GIN, with AtomEncoder/BondEncoder, no PathMask, binary cycle-length bins 4..11, and post-backbone single CC injection.

## 5. Structural feature findings

Distinct representations found:

- ZINC `node_cycle_counts`: binary-like node participation by cycle lengths 4..11; related dataset code only.
- Generic CSGNN co-membership support: runnable generic code, not MolHIV historical execution.
- MoleculeNet co-membership-degree feature: related pipeline, not MolHIV.
- Unified CEM binary + log1p count: current MolHIV implementation for lengths 3..R.
- Corrected Full CEM channels: same length/count channels with corrected V3 semantics and normalized adapters.
- R11 reconstruction: binary bins 4..11, no PathMask, non-exact.
- Paper `Feature_i`: paper text only. The index could mean individual cycle identity, cycle length, equivalence class, hash/enumeration bucket, or something else; unresolved.

The R11 reconstruction is classified as `plausible_nonexact_reconstruction`, not exact.

## 6. Path-channel findings

The historical 82.22 path-channel use is unknown. Paper MolHIV prose emphasizes a Section 4.4 feature added to GIN; path-first/cycle-first mentions and k-sensitivity stubs do not prove that 82.22 used no path channel, flat CP, chordless-path supports, BFS hops, stratified hops, path-first ordering, cycle-first ordering, or alternating updates.

Current `full_cem_bfs_cc` used BFS exact hops 1..3 after GINE and double-counted one-hop support. Corrected current uses BFS exact extra hops 2..3 only.

## 7. k=11 findings

Historical k=11 remains unresolved. It may have controlled maximum chordless-path length, maximum chordless-cycle length, both path and cycle, feature bins, message-passing radius, network depth, another value, or a selected table setting. It is not automatically mapped to current `K=11,R=11` or current `R=11` only.

Highest-confidence historical statement: paper text reports k=11 in MolHIV context. Highest-confidence implementation statement: current R11 reconstruction uses cycle-length binary bins 4..11 and no PathMask by explicit executable contract. These are not the same claim.

## 8. Training findings

Historical batch size, hidden dimension, dropout, epoch budget, optimizer, learning rate, weight decay, scheduler, warmup, class weighting, gradient clipping, initialization, dataloader workers, precision/AMP, deterministic flags, seed count, and seed values remain unknown for 82.22.

Current verified runner settings include batch size 32, Adam, lr 0.001, weight decay 0, hidden dimension 64, three layers, dropout 0, BCEWithLogitsLoss, no scheduler, no warmup, no class weighting, no gradient clipping, dataloader workers 0, float32/no AMP, and validation-only checkpointing.

ZINC defaults are not used to fill MolHIV unknowns.

## 9. Selection/test-policy findings

Historical selection metric, checkpoint selection split, hidden-dimension selection source, dropout selection source, k selection source, path/cycle order selection source, test evaluation frequency, and whether the test set was used for configuration selection are unknown.

It is unknown whether 82.22 was a single run, single seed, best seed, multi-seed mean, cross-validation mean, best test across k, validation-selected test, test-selected maximum, or another protocol.

Current repaired protocol is validation-best checkpoint selection and exactly one test evaluation after restoring the validation-best checkpoint. This is corrected future practice, not historical evidence.

## 10. Result provenance

`75.58`, `78.52`, and `82.22` are paper-number-only or untraceable from this repository as historical MolHIV executions. No raw CSV, config, command, seed, checkpoint, log, split trace, best epoch, test trace, or linked Git commit was recovered.

`79.27`, `81.32`, `80.17`, and `80.10` are retained in the result provenance ledger as searched claimed values with no recovered MolHIV execution artifact.

No misconduct is inferred.

## 11. Confirmed current settings

Confirmed current historical implementation: `full_cem_bfs_cc`, GINE, original one-hop GINE plus duplicate PathMask hop 1, PathMask hops 1..3, binary + log1p count cycle bins 3..6, post-backbone structural placement, official OGB split, and completed convergence-pilot protocol.

Confirmed corrected implementation: `corrected_full_cem_K3_R6`, GINE, original one-hop GINE only, extra PathMask hops 2..3, mean aggregation, LayerNorm, path gate, binary + log1p count bins 3..6, CC normalization/gate, post-backbone placement, and V3 cache requirement.

Confirmed non-exact reconstruction: `reconstruction_gine_cc_lenbin_R11`, GINE, no PathMask, binary cycle-length bins 4..11, post-backbone CC injection, official OGB split, and current validation-only/test-once policy.

## 12. Historical unknowns

Critical unknowns: historical split, exact backbone implementation, Feature_i semantics, path-channel use, k=11 semantics, training recipe, seed protocol, model selection/test policy, and 82.22 provenance.

## 13. Contradictions

No hard contradiction proves a different historical execution. Material mismatches exist between paper text and current implementations: paper says GIN while current reconstruction is GINE; current K3/R6 features differ from paper k=11 text; current corrected protocol is not historical evidence.

## 14. Four locked profiles

The committed lockfile defines:

- `current_historical_doublehop_verified`
- `current_corrected_k3r6_verified`
- `paper_text_literal`
- `reconstruction_gine_cc_lenbin_r11_v1`

Every field carries source, evidence class, confidence, direct recovery, and inference metadata.

## 15. Settings-lock classification

Classification: `settings_partially_locked`.

Exact historical settings remain unknown, but corrected current and non-exact reconstruction settings are sufficiently specified to label future work without claiming exact reproduction.

## 16. Allowed claims

- The current historical implementation can be described exactly.
- The corrected current implementation can be described exactly.
- The implemented non-exact R11 reconstruction can be described exactly.
- Historical 82.22 is untraceable from this repository based on recovered provenance.

## 17. Prohibited claims

- Do not call the R11 reconstruction an exact paper reproduction.
- Do not claim historical GIN execution when only current GINE is implemented.
- Do not claim old k=11 semantics are resolved.
- Do not treat ZINC settings as MolHIV settings.
- Do not treat paper numbers as executed artifacts.
- Do not claim reproduction of 82.22.

## 18. Minimal next experiment matrix

The matrix is documented in `results/molhiv/settings_lock/molhiv_next_experiment_matrix.csv` and is not approved for execution. Initial progression is bounded cache smoke, explicit full-cache approval, seed-0 integration, then validation-reviewed seeds 0,1,2.

## 19. Operations still prohibited

Full V3 cache build, seed-0 integration, GPU training, performance modes, full MolHIV dataset load for training, cache mutation, and any automatic experiment start remain prohibited.

## 20. Conditions needed to approve cache build and GPU execution

Approval requires explicit human authorization, clean source state for the intended run, reviewed settings profile, reviewed bounded cache smoke outcome, separate full-cache build plan, and explicit confirmation that the run is labeled corrected-current or non-exact reconstruction rather than exact paper reproduction.
