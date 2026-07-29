# CSGNN Chordless-Cycle Evidence Archive v1

Evidence cutoff: **2026-07-29 13:29:34 CST (UTC+08:00)**

Source base: `ad69fb7a01e9d33bb854f801b255761614896e88` on
`submission/aaai-csgnn-supplement-v1`

This is the lightweight, GitHub-facing archive of the experiments used to assess:

1. whether chordless-cycle information adds signal beyond edge- and
   exact-distance message passing;
2. whether selecting chordless cycles preserves the task utility of richer
   bounded-cycle representations;
3. how much structural and runtime cost is avoided by not materializing every
   bounded simple cycle.

The archive contains source, protocols, tests, aggregate CSV/JSON results,
completion receipts, self-audits, and a deterministic compressed package. It
does **not** contain raw datasets, caches, logs, or neural checkpoints.

## 中文摘要

这组实验形成了三段证据链：

- **增量有效性：** ZINC 上 `Full` 相对 `P` 在 10/10 seeds 获胜，`C`
  相对 `E` 在 5/5 seeds 获胜。IMDB-B 上 `C-E=+2.7` 个百分点，
  但 `Full-P=+0.5` 个百分点；IMDB-M 上 cycle 增量较弱。因此 cycle
  信息有任务价值，但 `Full` 并非在所有数据集都必须最好。
- **选择保真度：** ZINC 的 Exact All-Cycle 与 Full-Chordless
  预测表现接近，点估计偏向 Chordless。IMDB 上，同图 token 数完全一致的
  Budget-Matched All-Cycle 与 Full-Chordless 差值仅为 `+0.60` 和
  `+0.27` 个百分点，置信区间均跨零。
- **成本优势：** IMDB 共同前 43 图中，Exact All 的 cycle objects、
  incidences、枚举时间与 serialized bytes 相比 Chordless 膨胀数千倍。
  即便将 token 数强行匹配，Budget-Matched All 仍产生约 50% 更多
  node-cycle incidences，并使用约 24% 更多峰值 GPU allocation。

最稳妥的结论是：**Chordless cycles 提供增量结构信号，并在当前任务上保留
与更一般 bounded-cycle selection 接近的预测效用，同时使用更紧凑的结构
支持。** 这不是“Chordless 在理论上比 All-Cycle 更有表达力”的证明。

## 1. Experiment inventory and lifecycle status

| Block | Matrix | Status | Audit boundary |
|---|---:|---|---|
| ZINC P vs Full | 10 paired validation seeds | Complete | validation-only selection |
| ZINC E vs C | 5 paired validation seeds | Complete | validation-only control |
| ZINC Full-Chordless vs Exact All | 5 paired seeds | Complete | test once |
| ZINC mechanism controls | P-Wide 10; Static 5; Shuffled 5 | Complete | descriptive controls |
| IMDB Stage 0 | 2 datasets; paired first 43 graphs | Frozen | no training/CUDA |
| IMDB E/P/C/Full | 2 datasets × 10 folds × 1 seed × 4 variants | 80/80 | test once |
| IMDB Budget-Matched All | 2 datasets × 10 folds × 1 seed | 20/20 | test once |

The Budget-Matched pipeline passed:

- 12/12 targeted CPU tests;
- 1301/1301 repository regression tests at the experiment execution gate;
- 1306/1306 repository regression tests after adding this exporter and its
  five archive-integrity tests;
- cache identity and token-budget audits;
- one-batch GPU forward/backward/optimizer smoke;
- two-dataset one-fold smoke;
- test-leakage and test-once audits;
- the complete paired matrix and aggregation audit.

There was no automatic retry, resume, or seed substitution. Exact All-Cycle
preprocessing was not resumed.

## 2. Incremental value of chordless-cycle information

The strict incremental comparisons are `C-E` and `Full-P`. `C-P` is not an
incremental ablation because it simultaneously removes the distance channel and
adds the cycle channel.

### 2.1 ZINC

Lower MAE is better.

| Comparison | Paired scope | Mean MAE difference | Wins | Interpretation |
|---|---:|---:|---:|---|
| Full minus P | 10 validation seeds | −0.03382 | Full 10/10 | cycle signal beyond distance |
| C minus E | 5 validation seeds | −0.05714 | C 5/5 | cycle signal beyond edges |

For Full versus P, the validation interval was approximately
`[-0.03779, -0.02974]` with exact sign-flip `p=0.001953`.

### 2.2 IMDB E/P/C/Full

Test accuracy is reported as the mean over ten fixed outer folds; the matrix used
one initialization seed per fold.

| Dataset | E | P | C | Full |
|---|---:|---:|---:|---:|
| IMDB-B | 67.80 | 68.40 | 70.50 | 68.90 |
| IMDB-M | 46.87 | 43.87 | 47.40 | 44.40 |

Paired fold-level effects:

| Dataset | Comparison | Mean difference | 95% cluster-bootstrap CI | Winning folds |
|---|---|---:|---:|---:|
| IMDB-B | C−E | +2.70 pp | `[+0.30,+5.00]` | 8/10 |
| IMDB-B | Full−P | +0.50 pp | `[−2.40,+3.20]` | 5 wins, 2 ties |
| IMDB-M | C−E | +0.53 pp | `[−1.67,+2.80]` | 5/10 |
| IMDB-M | Full−P | +0.53 pp | `[−1.53,+2.47]` | 5 wins, 1 tie |

IMDB-B supplies directional evidence that the cycle channel adds value over the
edge-only model. Its incremental value after the exact-distance channel is much
smaller. IMDB-M is a weak or negative boundary result and does not support a
universal predictive-gain claim.

## 3. Selecting chordless cycles instead of all bounded cycles

### 3.1 Exact comparison on ZINC

The ZINC Exact All-Cycle control differs from Full-Chordless only in its bounded
cycle set.

| Metric | Full-Chordless | Exact All-Cycle | All minus Chordless |
|---|---:|---:|---:|
| Validation MAE | 0.14743 | 0.15301 | +0.00558 |
| Test MAE | 0.11950 | 0.12089 | +0.00139 |
| Cycle tokens, all splits | 32,819 | 32,824 | +5 |
| Node-cycle incidences | 184,002 | 184,032 | +30 |

Four of five test seeds favored Chordless, but the test interval crossed zero.
This supports comparable predictive utility, not formal equivalence or theoretical
superiority. Because the ZINC support sets differ by only five cycle tokens, ZINC
does not provide a meaningful efficiency contrast.

### 3.2 Budget-Matched comparison on IMDB

The IMDB control samples bounded simple cycles with a deterministic, label-free
rule and exactly matches the number of cycle tokens in every graph. It is named
**Budget-Matched All-Cycle**, not Exact All-Cycle.

| Dataset | Full-Chordless | Budget-Matched All | Difference | 95% CI | Wins / losses / ties |
|---|---:|---:|---:|---:|---:|
| IMDB-B | 68.90 ± 5.04 | 69.50 ± 6.42 | +0.60 pp | `[−2.60,+3.80]` | 5 / 3 / 2 |
| IMDB-M | 44.40 ± 3.61 | 44.67 ± 4.02 | +0.27 pp | `[−2.27,+3.07]` | 5 / 5 / 0 |

The exact fold-level sign-flip p-values were 0.773 and 0.896. These high
p-values do not establish equivalence; they show that this ten-fold, one-seed
pilot detected no reliable difference in either direction.

The sampled control is non-degenerate:

| Dataset | Matched tokens | Selected chorded tokens | Chorded fraction |
|---|---:|---:|---:|
| IMDB-B | 393,981 | 295,426 | 74.98% |
| IMDB-M | 459,408 | 344,281 | 74.94% |

## 4. Structural representation cost

### 4.1 Exact All-Cycle Stage 0

The cleanest time comparison is cycle-only enumeration on the same first 43
graphs. Ratios use Exact All divided by Chordless.

| Dataset | Cycle objects | Incidences | Enumeration wall time | Serialized bytes |
|---|---:|---:|---:|---:|
| IMDB-B | 2,541× | 4,890× | 966× | 4,043× |
| IMDB-M | 4,479× | 8,876× | 2,526× | 5,856× |

Absolute paired totals:

| Dataset | Chordless cycles | Exact All cycles | Chordless time | Exact All time |
|---|---:|---:|---:|---:|
| IMDB-B | 18,053 | 45,879,031 | 0.868 s | 838.900 s |
| IMDB-M | 8,927 | 39,987,016 | 0.230 s | 579.949 s |

Compact-array lower bounds remain thousands of times larger for Exact All, so
the result is not explained solely by Python object overhead.

The Exact All process was stopped by a preregistered application-level resource
threshold after the current graph completed. It must not be described as a
system OOM, crash, or a proof that all-cycle enumeration is impossible in
general.

### 4.2 Cost after matching token counts

| Dataset | Chordless incidences | Budget-All incidences | Increase | Chordless GPU | Budget-All GPU |
|---|---:|---:|---:|---:|---:|
| IMDB-B | 1,185,289 | 1,774,041 | +49.7% | 796 MiB | 990 MiB |
| IMDB-M | 1,378,983 | 2,066,841 | +49.9% | 964 MiB | 1,200 MiB |

Observed mean warm-epoch times were 5.67 versus 12.75 seconds on IMDB-B and
10.70 versus 17.00 seconds on IMDB-M. These runs shared GPU hardware with other
workloads, so wall times are observational telemetry rather than isolated
microbenchmarks. Incidence counts and process-local peak GPU allocation are the
more reliable cost evidence.

## 5. Mechanism controls

- A parameter-matched, cycle-blind P-Wide control lost to Full on all ten ZINC
  seeds; its mean validation-MAE gap was approximately +0.03123.
- Shuffling node-cycle incidence alignment worsened validation MAE by
  approximately +0.02723 over five seeds, supporting the importance of correct
  incidence identity.
- Static cycle-count features were only about +0.00725 MAE behind Full over five
  seeds. Static counts therefore explain a substantial portion of the gain, and
  the dynamic incidence mechanism should not be presented as the sole cause.
- Full improved over P in every descriptive ZINC cycle-count bucket, but the
  overlapping-cycle bucket did not show the largest benefit. This is mixed or
  negative evidence for a strong overlapping-cycle-specific mechanism claim.

## 6. Supported and unsupported claims

Supported, with the stated dataset and protocol scope:

- chordless-cycle information can add predictive signal beyond edge-only and
  edge-plus-distance message passing;
- Exact All-Cycle support can expand by orders of magnitude on dense social
  graphs;
- Full-Chordless and more general bounded-cycle controls have close point
  performance in the completed ZINC and IMDB comparisons;
- chordless selection substantially reduces explicit structural support cost.

Not supported:

- Chordless cycles are formally more expressive than All-Cycle;
- Full is universally the most accurate variant;
- IMDB Full-Chordless is predictively equivalent to IMDB Exact All-Cycle;
- memory or scalability reductions are universal across datasets;
- overlapping cycles alone explain the predictive gain;
- shared-machine timing is an isolated hardware benchmark.

## 7. Archive layout and verification

`data/` mirrors each selected aggregate artifact under its original repository
path. `archive_manifest.json` records the original path, archived path, byte
count, and SHA-256 for every file. `source_manifest.sha256` binds all source and
archived evidence files. `package.sha256` binds the deterministic tarball.

Rebuild:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/export_csgnn_chordless_cycle_evidence_v1.py
```

Verify without rewriting:

```bash
PYTHONPATH=/data3/qhu/CSGNN/codes \
  /data3/qhu/csgnn-venv/bin/python \
  codes/scripts/export_csgnn_chordless_cycle_evidence_v1.py --verify
```

The compressed archive reconstructs the source/config/test files at their
repository-relative paths and includes this README, the manifests, and all
selected aggregate evidence. It deliberately excludes caches, checkpoints,
logs, raw datasets, and incomplete or superseded run directories.
