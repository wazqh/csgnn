# Synthetic Protocol Audit

Phase C separates deterministic structural refinement from legacy untrained-neural threshold reproduction.

1. EXP data layout: `codes/synthetic/data/EXP/EXP.txt` begins with `1200`, followed by one graph record at a time. Each graph record has a node count and label, then one adjacency-list row per node. Node features in the legacy loader are all ones.

2. EXP designated pairs: the file has 1200 graphs with paired graph sizes and alternating labels in consecutive order. The implemented protocol treats graph `2i` and graph `2i+1` as the designated pair, yielding 600 full EXP pairs.

3. Separate pair file: no separate EXP pair file was found in the repository. The consecutive layout is inferred from `EXP.txt` and the legacy loader order.

4. GRAPH8C graph count and protocol: `graph8c.g6` contains 11117 graphs. The protocol is all unordered pairs within this file, counted by signature buckets for deterministic methods.

5. SR25 graph count and protocol: `sr251256.g6` contains 15 graphs, so the within-family unordered-pair denominator is 105.

6. Available SR-family files: `graph8c.g6`, `sr16622.g6`, `sr251256.g6`, `sr261034.g6`, `sr281264.g6`, `sr291467.g6`, `sr351668.g6`, `sr351899.g6`, `sr361446.g6`, `sr401224.g6`.

7. Original epsilon: legacy `codes/synthetic/main.py` uses `eps=1e-5` in `_isomorphism`.

8. Original model initialization and readout: legacy is untrained `CSGNN(predict=False)`, reset per seed, `model.eval()`, graph embeddings returned by global add pooling.

9. Original all-one node-feature behavior: EXP and SR25 loaders build `np.ones((num_nodes, 1))`.

10. Original radius/cycle setting: legacy configs set dataset/model cutoff values; current accepted preprocessing uses `networkx_chordless_cycles` and `chordless_dfs_pruned`.

11. Previous smoke issue: the old runner used `torch.pdist` over all loaded embeddings, so four EXP graphs became six unordered pairs. This is incorrect for EXP.

12. Protocol correction: EXP uses consecutive designated pairs only; GRAPH8C uses all unordered pairs with bucket/blockwise counting; SR files use all unordered pairs within a single family only.

13. Data integrity issue: the checked-in `EXP.txt` header declares 1200 graphs, but strict parsing reaches EOF inside graph 998. Therefore the repository copy cannot support the required 600-pair full EXP production run. Bounded `limit_pairs` smoke remains valid only with `--allow_truncated_smoke` because it reads initial records before the malformed graph.

14. Official EXP recovery: Phase C.2 validates `datasets/sources/GNN-RNI/Data/EXP/GRAPHSAT.txt` from upstream commit `43c69c06462d3a165ba2b532d76cbc045fc767d7`, SHA-256 `16f24a5ad96400b2d53eb5cd2843fb2006e50ed67821f6c4abe5ae23100bf899`. The official file has 1200 complete graphs and 600 consecutive designated pairs; the 998 complete graphs in the truncated local prefix match the official source exactly. Full EXP runs use the ignored validated copy at `datasets/validated/EXP/GRAPHSAT.txt`.
