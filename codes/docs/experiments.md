# CSGNN Experiment System

All commands below assume the repository root is `/data3/qhu/CSGNN` and the
Python interpreter is `/data3/qhu/csgnn-venv/bin/python`.

Write outputs only to explicit `--save_dir`, `--log_dir`, and `--cache_dir`
locations. Full runs are expected to skip completed per-seed or per-fold result
files. Expensive preprocessing can take hours on large OGB and SR-series
datasets; run smoke or pilot modes first.

## Standard Result Schema

Per-run CSV:

`dataset,task_family,model,backbone,variant,seed,fold,split,metric,value,best_epoch,num_params,epochs,batch_size,lr,k,use_chordless_encoding,use_cp,use_cc,use_lstm,use_residual,preprocess_time_sec,train_time_sec,eval_time_sec,total_time_sec,peak_gpu_mem_mb,cache_hit,cache_miss,run_status,error`

Summary CSV:

`dataset,task_family,model,backbone,variant,split,metric,num_runs,mean,std,min,max,stderr,seeds,k,use_chordless_encoding,use_cp,use_cc,use_lstm,use_residual`

## Original Benchmark Smoke Commands

Synthetic GRAPH8C:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_synthetic.py \
  --dataset GRAPH8C --limit_graphs 2 --smoke --device cpu \
  --save_dir results/smoke/synthetic --log_dir logs/smoke/synthetic --cache_dir cache/smoke/synthetic
```

Synthetic EXP:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_synthetic.py \
  --dataset EXP --limit_pairs 2 --smoke --device cpu \
  --save_dir results/smoke/synthetic --log_dir logs/smoke/synthetic --cache_dir cache/smoke/synthetic
```

Synthetic SR25:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_synthetic.py \
  --dataset SR25 --limit_graphs 2 --smoke --device cpu \
  --save_dir results/smoke/synthetic --log_dir logs/smoke/synthetic --cache_dir cache/smoke/synthetic
```

ZINC:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_zinc.py \
  --dataset ZINC --variant csgnn_final --epochs 1 --seeds 0 --limit_graphs 128 --smoke --device cuda \
  --save_dir results/smoke/zinc --log_dir logs/smoke/zinc --cache_dir cache/smoke/zinc
```

TU:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_tu.py \
  --dataset IMDB-BINARY --model GIN --variant base --epochs 1 --seeds 0 --one_fold --smoke --device cuda \
  --save_dir results/smoke/tu --log_dir logs/smoke/tu --cache_dir cache/smoke/tu
```

ogbg-MOLHIV:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_ogb_molhiv.py \
  --dataset ogbg-molhiv --model GIN --variant base --epochs 1 --seeds 0 --limit_graphs 128 --smoke --device cuda \
  --save_dir results/smoke/molhiv --log_dir logs/smoke/molhiv --cache_dir cache/smoke/molhiv
```

SR efficiency:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_sr_efficiency.py \
  --sr_name SR25 --limit_graphs 2 --smoke --device cpu \
  --save_dir results/smoke/sr_efficiency --log_dir logs/smoke/sr_efficiency --cache_dir cache/smoke/sr_efficiency
```

Memory benchmark:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_memory_benchmark.py \
  --dataset IMDB-BINARY --model CSGNN --epochs 1 --seeds 0 --limit_graphs 128 --smoke --device cuda \
  --save_dir results/smoke/memory --log_dir logs/smoke/memory --cache_dir cache/smoke/memory
```

## Reviewer-Added Commands

MoleculeNet base:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_moleculenet.py \
  --dataset BBBP --model GIN --epochs 1 --seeds 0 --limit_graphs 64 --smoke --device cuda \
  --save_dir results/moleculenet_smoke --cache_dir cache/moleculenet
```

MoleculeNet chordless CP+CC:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_moleculenet.py \
  --dataset BBBP --model GIN --epochs 1 --seeds 0 --limit_graphs 64 --smoke --device cuda \
  --use_chordless_encoding --use_cp --use_cc --k 5 \
  --save_dir results/moleculenet_smoke --cache_dir cache/moleculenet
```

BACE/BBBP/TOX21 data pilots:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_moleculenet.py \
  --dataset BACE --model GIN --pilot_data_only --split scaffold --seeds 0 --device cuda \
  --save_dir results/moleculenet_pilot --cache_dir cache/moleculenet
```

MolPCBA smoke:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_ogb_graph.py \
  --dataset ogbg-molpcba --model GIN --variant base --epochs 1 --seeds 0 --limit_graphs 128 --smoke --device cuda \
  --save_dir results/smoke/molpcba --log_dir logs/smoke/molpcba --cache_dir cache/smoke/molpcba
```

Preprocessing cost pilot:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_preprocess_cost.py \
  --dataset BBBP --k_values 5 --limit_graphs 64 --smoke --device cpu \
  --save_dir results/smoke/preprocess_cost --log_dir logs/smoke/preprocess_cost --cache_dir cache/smoke/preprocess_cost
```

Molecule visualization:

```bash
/data3/qhu/csgnn-venv/bin/python codes/scripts/visualize_molecule_chordless.py \
  --dataset BBBP --k 5 --num_examples 1 --out_dir results/figures/bbbp --format png --limit_graphs 1 --cache_dir cache
```

Node-level scope report:

```bash
/data3/qhu/csgnn-venv/bin/python codes/experiments/run_node_scope.py \
  --dataset Cora --mode unsupported_report --smoke \
  --save_dir results/node_scope --log_dir logs/node_scope --cache_dir cache/node_scope
```

## Aggregation, Tables, and Significance

Aggregate per-run CSVs:

```bash
/data3/qhu/csgnn-venv/bin/python codes/scripts/aggregate_results.py \
  --input_csv results/some_per_seed.csv --out results/some_summary.csv
```

Check schema:

```bash
/data3/qhu/csgnn-venv/bin/python codes/scripts/check_result_schema.py \
  --csv results/some_per_seed.csv --schema run
```

Export tables:

```bash
/data3/qhu/csgnn-venv/bin/python codes/scripts/export_tables.py \
  --input_csv results/some_summary.csv --out_csv tables/table.csv --out_tex tables/table.tex --table moleculenet
```

Matched TU significance:

```bash
/data3/qhu/csgnn-venv/bin/python codes/scripts/significance.py \
  --input_dir results/tu --dataset DD --method CSGNN --baselines GIN GCN --out results/significance/dd.csv
```

## Full Run Notes

Full reproduction should be launched only after smoke checks pass. Use the same
commands without `--smoke` and without limiting flags such as `--limit_graphs`
or `--limit_pairs`. For full MoleculeNet scaffold splits, undefined ROC-AUC is
reported as an error rather than silently falling back to a random split.

Large OGB, ZINC, SR-series, and preprocessing-cost jobs can consume substantial
time and GPU memory. Use isolated save/log/cache directories per experiment
family so reruns can resume cleanly without overwriting prior outputs.
