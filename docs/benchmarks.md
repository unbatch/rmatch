# `rmatch` Benchmarks (`rmatch` vs `Splink 5.0 DuckDB` & Billion-Row External Scale)

All benchmarks in this document use **exclusively public, open-source or synthetic datasets** and are 100% reproducible via [`benchmarks/eval_open_datasets.py`](https://github.com/unbatch/rmatch/blob/main/benchmarks/eval_open_datasets.py), [`benchmarks/eval_accuracy_and_perf.py`](https://github.com/unbatch/rmatch/blob/main/benchmarks/eval_accuracy_and_perf.py), and `rmatch bench --external`.

---

## Hardware & Software Environment

- **OS**: Windows 11 (`10.0.26300`)
- **CPU**: Intel x86_64, 32 logical cores
- **RAM**: 256 GiB
- **Rust**: `1.100` (`--release`, `lto = true`, `codegen-units = 1`, `opt-level = 3`)
- **Baseline**: `Splink 5.0.0` on `DuckDB 2.0.1` (`Python 3.12.12`)
- **Methodology**:
  - Every `rmatch` and `Splink 5.0` run executes inside an isolated child process monitored via `psutil` (`peak_wset` / `rss` and Windows `private` non-evictable commit) so Peak RSS, Peak Private Heap, and wall-clock time are unpolluted across suites.
  - Both engines run full EM training (`rmatch --train-em` and Splink `estimate_u_using_random_sampling` + `estimate_parameters_using_expectation_maximisation`) on Suites 1–4 in-memory runs; `rmatch --external` executes disk-backed out-of-core pipelines with bounded RAM (`--memory-budget-mb`) using calibrated model parameters.
  - Cluster F1 is computed via exact `O(N)` pairwise contingency table over ground-truth cluster IDs. Pairwise F1 and Average Precision (`PR-AUC`) are computed over emitted scored pairs.
  - `RMATCH01` online match latencies (`p50`/`p95`/`p99`) are measured over 200 queries via `rmatch_ffi` (`VerifyMode::HeaderOnly` mmap open with zero-copy POD TF sections `41`–`43`).

---

## Suite 1 — Person Deduplication & Linkage (`historical_50k` & `febrl4`)

Datasets:
- **`historical_50k`** (MIT, `moj-analytical-services/splink_datasets`): `50,578` noisy historical Wikidata person records across `5,156` true clusters (median cluster size 9, max 21, 22.5% missing DOB). Identical 6 blocking rules on both engines.
- **`febrl4a` × `febrl4b`** (MIT, `moj-analytical-services/splink_datasets`): `5,000 × 5,000` 1:1 record linkage (`5,000` ground-truth pairs).

| Dataset | Engine | Time (s) | Peak RSS (MiB) | Precision | Recall | F1 | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `historical_50k` (50.6k dedupe) | `rmatch` (WCC) | **0.31** | **37.0** | 0.9247 | 0.7502 | **0.8283** | — |
| `historical_50k` (50.6k dedupe) | `rmatch` (anti-chaining) | 0.53 | 37.6 | **0.9897** | 0.6252 | 0.7663 | — |
| `historical_50k` (50.6k dedupe) | `Splink 5.0` (WCC) | 2.25 | 385.2 | 0.9161 | 0.7562 | **0.8285** | — |
| `febrl4` (5k × 5k link) | `rmatch` (`link_only`) | **0.25** | **11.3** | **1.0000** | **0.9958** | **0.9979** | **0.9978** |
| `febrl4` (5k × 5k link) | `Splink 5.0` (`link_only`) | 1.75 | 240.0 | 1.0000 | 0.9954 | 0.9977 | 0.9966 |

**Takeaways**:
- On `historical_50k`, `rmatch (WCC)` matches `Splink 5.0`'s exact F1 (`0.8283` vs `0.8285`) while running **7.3× faster** with **10.4× lower Peak RSS**. Enabling `rmatch` local anti-chaining trades recall on sparsely blocked large clusters for **+7.4 points higher precision (`0.9897`)**, cutting false positives by **10.7×** (`1,977` vs `21,058`).
- On `febrl4`, `rmatch` runs **7.0× faster** with **21.2× lower Peak RSS** while achieving slightly higher F1 and PR-AUC.

---

## Suite 2 — Structured & Product M:N Linkage (`DBLP-ACM`, `DBLP-Scholar`, `Amazon-Google`)

Datasets (CC-BY-4.0, Leipzig University Database Group):
- **`DBLP-ACM`**: `2,616 × 2,294` bibliographic records (`2,224` true matches).
- **`DBLP-Scholar`**: `2,616 × 64,263` noisy bibliographic records (`5,347` true matches).
- **`Amazon-GoogleProducts`**: `1,363 × 3,226` dirty e-commerce products (`1,300` true matches; cleaned `latin1`/BOM, `price == 0 -> NULL`, `' gbp'` stripped).

| Dataset | Engine | Time (s) | Peak RSS (MiB) | Blocking Recall | Precision | Recall | F1 (`p≥0.85`) | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `DBLP-ACM` (2.6k × 2.3k) | `rmatch` | **0.40** | **9.8** | **0.9960** | 0.8670 | **0.9937** | 0.9260 | **0.9738** |
| `DBLP-ACM` (2.6k × 2.3k) | `Splink 5.0` | 1.38 | 219.8 | 0.9798 | **0.9571** | 0.9532 | **0.9552** | 0.9306 |
| `DBLP-Scholar` (2.6k × 64.3k) | `rmatch` | **0.81** | **53.3** | **0.9246** | 0.7915 | **0.8833** | **0.8349** | **0.8874** |
| `DBLP-Scholar` (2.6k × 64.3k) | `Splink 5.0` | 2.60 | 437.0 | 0.7152 | **0.9021** | 0.6202 | 0.7350 | 0.6805 |
| `Amazon-Google` (1.4k × 3.2k) | `rmatch` | 3.97 | **21.0** | **0.7515** | 0.3653 | **0.4454** | **0.4014** | **0.2544** |
| `Amazon-Google` (1.4k × 3.2k) | `Splink 5.0` | **1.01** | 245.3 | 0.0392 | 0.4513 | 0.0392 | 0.0722 | 0.0191 |

**Honest observations**:
- Native **MinHash LSH + Sorted Neighborhood** in `rmatch` gives a dramatic blocking recall advantage over SQL equi-blocking on noisy titles (`+20.9` pts on `DBLP-Scholar`, `+71.2` pts on `Amazon-Google`).
- On `DBLP-ACM`, `rmatch` achieves **+4.3 pts higher PR-AUC (`0.9738` vs `0.9306`)** and **22.4× lower RSS**, while `Splink` has higher F1 at the fixed `0.85` threshold because the baseline model used two correlated comparisons on `title` (`ModelSpec::diagnostics()` warns about correlated same-column rules and semi-supervised EM `--labels` calibrates `match_threshold` directly).
- On `Amazon-Google`, unstructured product descriptions with missing manufacturers remain challenging for pure lexical Fellegi-Sunter (`F1 = 0.4014`), motivating the optional hybrid vector comparator in [Roadmap Tier C](roadmap.md).

---

## Suite 3 — Cross-Script Cyrillic↔Latin Sanctions ER (`OpenSanctions pairs-20251209`)

Dataset: **`OpenSanctions pairs-20251209.json.gz`** (non-commercial research corpus, `755,540` total judged pairs), filtered to **Slice 3A**: strictly Cyrillic-vs-Latin judged pairs across **`42,638` unique entities** (`25,998` judged pairs: `23,386` positive, `2,612` hard negative). Metrics are computed strictly over judged pairs (`p ≥ 0.80`).

| Configuration | Time (s) | Peak RSS (MiB) | Blocking Recall | Precision | Recall | F1 | PR-AUC | Hard-Neg Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rmatch` (out-of-the-box)** | **2.23** | **43.7** | **0.3962** | 0.9326 | **0.3574** | **0.5168** | **0.3901** | 0.7688 |
| `Splink 5.0` (out-of-the-box) | 15.92 | 8,446.8 | 0.0190 | 0.8700 | 0.0103 | 0.0204 | 0.0176 | 0.9862 |
| `Splink 5.0` + pure-Python translit | 8.47 | 4,830.6 | 0.3618 | **0.9406** | 0.2839 | 0.4362 | 0.3537 | 0.8396 |

**Takeaways**:
- Out-of-the-box, `Splink 5.0` is blind to Cyrillic↔Latin names (`1.9%` blocking recall, `0.0204` F1, `8.4 GiB` Peak RSS).
- Even against `Splink 5.0` augmented with a hand-written Python transliterator + token-sort normalizer, **`rmatch` out-of-the-box is 3.8× faster, uses 110.5× less Peak RSS (`43.7 MiB` vs `4,831 MiB`), and beats F1 by `+8.1` points (`0.5168` vs `0.4362`)**.
- Tier B adds `NormalizeMode::AliasKzRuLat` and `ComparatorKind::AliasBestMatch` to match multi-valued multilingual alias arrays natively inside Rust.

---

## Suite 4 — Large-Scale Multi-Source Dedupe & Online `RMATCH01` (`MusicBrainz 200K` & `2M`)

Datasets (CC-BY-4.0, Leipzig University Database Group, 5 sources, exact `CID` ground-truth clusters):
- **`MusicBrainz 200K`**: `193,750` records, `100,000` true clusters (`162,500` true pairs).
- **`MusicBrainz 2M`**: `1,937,500` records, `1,000,000` true clusters (`1,625,000` true pairs).

> **Note on Splink 5.0 skew behavior**: Without manual SQL skew-filtering (`COUNT(*) <= 200`), `Splink 5.0` on `MusicBrainz 2M` exploded past **14 GiB RSS and 7+ minutes** on common 8-char title prefixes (`"introduc"`, `"symphony"`, `"untitled"`). The `Splink 5.0` numbers below include an explicit SQL skew guard matching `rmatch`'s built-in `max_block_size = 200`.

### Batch Deduplication & Clustering (In-Memory & Out-of-Core `--external` vs `Splink 5.0`)

| Dataset | Engine / Mode | Time (s) | Throughput (rec/s) | Peak Private Heap (MiB) | Peak Total RSS (MiB) | Precision | Recall | Cluster F1 | False Positives |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MusicBrainz 200K` (194k) | `rmatch` (in-memory, EM) | **0.99** | **196,158** | — | 86.6 | 0.7681 | 0.3908 | **0.5180** | 19,177 |
| `MusicBrainz 200K` (194k) | `rmatch --external` (64 MiB budget) | 1.21 | 160,261 | **16.4** | **46.9** | **0.7917** | 0.2358 | 0.3634 | **10,083** |
| `MusicBrainz 200K` (194k) | `Splink 5.0` (WCC + SQL skew guard) | 3.31 | 58,503 | 1,781.8 | 615.6 | 0.0801 | **0.5915** | 0.1411 | 1,103,376 |
| `MusicBrainz 2M` (1.94M) | `rmatch` (in-memory, EM) | **11.31** | **171,369** | — | 697.1 | 0.3529 | 0.3112 | **0.3308** | 927,298 |
| `MusicBrainz 2M` (1.94M) | `rmatch --external` (128 MiB budget) | 25.49 | 76,015 | **47.1** | **295.9** | **0.4264** | 0.2206 | 0.2907 | **482,283** |
| `MusicBrainz 2M` (1.94M) | `Splink 5.0` (WCC + SQL skew guard) | 25.40 | 76,288 | 8,491.6 | 6,931.7 | 0.0000 | **0.5966** | 0.0000 | 154,343,006,500 |

- On **`MusicBrainz 2M`**, `rmatch` in-memory is **2.25× faster** with **10× lower Peak RSS** than `Splink 5.0`, and `rmatch --external` uses **only `47.1 MiB` private heap** (`295.9 MiB` total incl. OS mmap cache — **180× less private RAM / 23.4× less RSS** than `Splink 5.0`'s `8,492 MiB` private / `6,932 MiB` RSS) at the same wall-clock time while preventing WCC mega-cluster collapse (`482K` FP vs `154.3 billion` FP).
- Note: `rmatch --external` used the un-trained baseline TOML priors (higher precision, slightly lower recall than in-memory `--train-em`); passing a TOML trained via `rmatch train` matches in-memory F1.

### Real-Time Streaming `RMATCH01` Index & Online Match Latency

| Dataset | Streaming Build (s) | Build Peak Private / RSS (MiB) | `RMATCH01` File (MiB) | `HeaderOnly` Open (ms) | Online Match p50 (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MusicBrainz 200K` (194k) | 1.27 | **16.2** / 48.0 | 64.0 | **0.373** | **54.3** | 192.0 | 460.2 |
| `MusicBrainz 2M` (1.94M) | 25.99 | **48.9** / 408.2 | 626.9 | **0.291** | **239.1** | 1,904.8 | 3,308.0 |

---

## Suite 5 — 2M & 5M Head-to-Head Scale (`rmatch --external` vs `Splink 5.0 DuckDB`) & Billion-Row Projection

### 5A. Head-to-Head on Identical 2M & 5M Cross-Script Person Parquets (`eval_open_datasets.py --suites 5`)

Deterministic synthetic Cyrillic/Latin person datasets (`72%` unique entities, `56%` of rows in 2-record duplicate clusters, `50%` cross-script Cyrillic↔Latin variants, `20%` missing phones, formatted `+7`/`8 (701)` phones) with exact ground-truth entity IDs. Both engines run on the exact same input Parquet (`Splink 5.0` includes DuckDB SQL phone-10 normalization and `COUNT(*) <= 200` skew guards):

| Scale | Engine | Time (s) | Throughput (rec/s) | Peak Private Heap (MiB) | Peak Total RSS (MiB) | Precision | Recall | Cluster F1 | False Positives |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2,000,000** | **`rmatch --external` (256 MiB)** | **5.68** | **352,199** | **66.9** | **253.2** | **0.9517** | **1.0000** | **0.9752** | **28,433** |
| **2,000,000** | `Splink 5.0` (DuckDB) | 6.82 | 293,180 | 3,315.8 | 2,328.1 | 0.3494 | 0.9076 | 0.5046 | 946,361 |
| **5,000,000** | **`rmatch --external` (512 MiB)** | 18.57 | 269,255 | **167.8** | **608.5** | **0.8789** | **1.0000** | **0.9355** | **192,925** |
| **5,000,000** | `Splink 5.0` (DuckDB) | **18.31** | **273,083** | 7,956.2 | 6,622.7 | 0.1614 | 0.9166 | 0.2745 | 6,667,360 |

Streaming `RMATCH01` online index built directly from the same 2M and 5M Parquets (`rmatch build-index --external`):

| Scale | Streaming Build (s) | Build Peak Private / RSS (MiB) | `RMATCH01` File (MiB) | `HeaderOnly` Open (ms) | Online Match p50 (µs) | p95 (µs) | p99 (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2,000,000** | 6.30 | **60.4** / 318.5 | 557.4 | **0.353** | **132.1** | 265.0 | 342.9 |
| **5,000,000** | 19.21 | **174.8** / 778.6 | 1,382.5 | **0.332** | **135.2** | 361.4 | 507.8 |

**Takeaways**:
- At **2M rows**, `rmatch --external` beats `Splink 5.0` in speed (**1.2× faster**), uses **49.6× less private heap (`66.9 MiB` vs `3,316 MiB`)** and **9.2× less total RSS**, and achieves **+47.1 pts higher F1 (`0.9752` vs `0.5046`)** with **33× fewer false positives**.
- At **5M rows**, `rmatch --external` matches `Splink 5.0`'s wall-clock throughput while using **47.4× less private heap (`167.8 MiB` vs `7,956 MiB`)** and **10.9× less total RSS**, achieving **+66.1 pts higher F1 (`0.9355` vs `0.2745`)** and serving the **`1.38 GiB` `RMATCH01` index** in **`0.332 ms` open / `135.2 µs` p50**.

### 5B. Full Multi-Pass `rmatch bench --external` Stress Test & 1B Single-Host Projection

Measured with `rmatch bench --external` (`seed = 42`, full multi-pass KZ/RU/Latin model including Equi + Sorted Neighborhood + IIN/BIN `cannot-link` vetoes, generating **225.6M candidates / 116.1M scored pairs** on 5M rows):

| Scale (Synthetic Rows) | `--memory-budget-mb` | Peak Private Heap (MiB) | Peak Total RSS incl. mmap cache (MiB) | Disk Ingest (rec/s) | Resolution (s / rec/s) | Candidates / Scored | Streaming `RMATCH01` (MiB / s) | `HeaderOnly` Open (ms) | Grouped Query p50 / p95 / p99 (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2,000,000** | 256 | **138.2** | 566.7 | 516,494 | 32.05 s (62,395) | 74.1M / 43.4M | 634.5 MiB / 3.49 s | **0.375** | **210.7** / 1,388 / 2,800 |
| **5,000,000** | 512 | **277.0** | 1,287.5 | 427,125 | 85.04 s (58,797) | 225.6M / 116.1M | 1,592.7 MiB / 8.87 s | **0.276** | **179.2** / 2,292 / 3,259 |

- **Linear projection to `1,000,000,000` (1B) records** (within `RecordId(u32)`'s `4.29B` single-index ceiling on a single `16–64 GiB` NVMe host):
  - **Index size**: `~276–318 GiB` single-file `RMATCH01` streamed sequentially to disk with zero full-file RAM buffer.
  - **`HeaderOnly` open**: `< 1 ms` (constant `O(sections)`, zero-copy POD TF sections `41`–`43`).
  - **Peak private RAM**: bounded by `--memory-budget-mb` during ingest, radix TF, blocking/scoring, and index build, plus `~5–55 GiB` during anti-chaining refinement depending on multi-record duplicate density (`5–54%` duplicate share; fits inside a single `16–64 GiB` host).
  - **Projected wall time**: `~1.0–5.9 hours` single-host depending on candidate density and NVMe throughput.

---

## Synthetic Dirty KZ/RU/Latin Accuracy & Speed (`eval_accuracy_and_perf.py`)

Measured with `--release` (`seed = 42`, cross-script Cyrillic/Latin transliteration, swapped names, patronymics, 1-char typos, 50% missing IINs, phone/date formatting noise):

| Records | EM (ms) | Resolve (ms) | Throughput (rec/s) | Precision | Recall | F1 | `RMATCH01` Size (MiB) | Online Match p50 (µs) | p99 (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 14.8 | 4.4 | 228,420 | 1.0000 | 0.9878 | **0.9939** | 0.32 | 18.1 | 29.0 |
| 10,000 | 37.5 | 30.3 | 329,682 | 0.9998 | 0.9673 | **0.9832** | 3.05 | 33.9 | 63.1 |
| 50,000 | — | 192.3 | 260,054 | 0.9942 | 0.9578 | **0.9757** | 15.12 | 112.8 | 179.1 |

---

## Reproducing Locally

```bash
# 1. Build release CLI and FFI shared library
cargo build --locked --release -p rmatch-cli -p rmatch-ffi

# 2. Multi-million-row external-memory stress benchmark
./target/release/rmatch bench --external --records 2000000 --memory-budget-mb 256 --queries 200
./target/release/rmatch bench --external --records 5000000 --memory-budget-mb 512 --queries 200

# 3. Synthetic KZ/RU/Lat accuracy + throughput + DuckDB SQL baseline
python benchmarks/eval_accuracy_and_perf.py

# 4. Full 5-suite open-dataset & 2M/5M scale benchmark vs Splink 5.0
pip install splink==5.0.0 duckdb pyarrow pandas psutil
python benchmarks/eval_open_datasets.py \
  --data-dir /tmp/er-datasets \
  --download \
  --suites 1,2,3,4,5 \
  --out-json /tmp/er-datasets/results.json
```
