# `rmatch` Benchmarks (`rmatch` vs `Splink 5.0 DuckDB`, 10M External Scale & `rmatchd` HTTP)

All benchmarks in this document use **exclusively public, open-source or synthetic datasets** and are 100% reproducible via [`benchmarks/eval_open_datasets.py`](https://github.com/unbatch/rmatch/blob/main/benchmarks/eval_open_datasets.py), [`benchmarks/eval_accuracy_and_perf.py`](https://github.com/unbatch/rmatch/blob/main/benchmarks/eval_accuracy_and_perf.py), and `rmatch bench --external`.

---

## Hardware & Software Environment

- **OS**: Windows 11 (`10.0.26300`)
- **CPU**: Intel x86_64, 32 logical cores
- **RAM**: 256 GiB
- **Rust**: `1.100` (`--release`, `lto = true`, `codegen-units = 1`, `opt-level = 3`)
- **Baseline**: `Splink 5.0.0` on `DuckDB 2.0.1` (`Python 3.13.11`)
- **Methodology**:
  - Every `rmatch` and `Splink 5.0` run executes inside an isolated child process monitored via `psutil` (`peak_wset` / Peak Total RSS and Windows `private` non-evictable commit, or `memory_full_info().uss` on Unix) so Peak RSS, Peak Private Heap, and wall-clock time are unpolluted across suites.
  - Both engines run full EM training (`rmatch --train-em` and Splink `estimate_u_using_random_sampling` + `estimate_parameters_using_expectation_maximisation`) on Suites 1–4; for `rmatch --external` on Suite 4, EM parameters are trained first via `rmatch train` on a sample and passed via `--model`.
  - Cluster F1 is computed via exact `O(N)` pairwise contingency table over ground-truth cluster IDs. Pairwise F1, `Candidate Recall @ review`, and Average Precision (`PR-AUC`) are computed over emitted scored pairs.
  - `RMATCH01` online match latencies (`p50`/`p95`/`p99`) are measured via `rmatch_ffi` (`VerifyMode::HeaderOnly` mmap open + `rmatch_index_warm_hybrid()` + grouped matching `rmatch_index_match_grouped_bits_json`) over 200 mixed hit/miss queries (75% hit, 25% synthetic miss) after 20 excluded warmup queries.
  - All GiB values use true binary gibibytes (`MiB / 1024`).

---

## Suite 1 — Person Deduplication & Linkage (`historical_50k` & `febrl4`)

Datasets:
- **`historical_50k`** (MIT, `moj-analytical-services/splink_datasets`): `50,578` noisy historical Wikidata person records across `5,156` true clusters (median cluster size 9, max 21, 22.5% missing DOB). Identical 6 blocking rules on both engines.
- **`febrl4a` × `febrl4b`** (MIT, `moj-analytical-services/splink_datasets`): `5,000 × 5,000` 1:1 record linkage (`5,000` ground-truth pairs). `rmatch` uses cross-column `swap_column` (`given_name <-> surname`).

| Dataset | Engine | Time (s) | Peak RSS (MiB) | Precision | Recall | F1 | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `historical_50k` (50.6k dedupe) | `rmatch` (WCC) | **0.28** | **38.9** | 0.9247 | 0.7500 | **0.8283** | — |
| `historical_50k` (50.6k dedupe) | `rmatch` (anti-chaining) | 0.57 | **38.0** | **0.9899** | 0.6253 | 0.7665 | — |
| `historical_50k` (50.6k dedupe) | `Splink 5.0` (WCC) | 1.84 *(wall 2.50)* | 392.4 | 0.9161 | 0.7562 | **0.8285** | — |
| `febrl4` (5k × 5k link) | `rmatch` (`link_only`) | **0.19** | **13.7** | **1.0000** | **0.9978** | **0.9989** | **0.9986** |
| `febrl4` (5k × 5k link) | `Splink 5.0` (`link_only`) | 1.49 *(wall 2.09)* | 239.4 | 1.0000 | 0.9954 | 0.9977 | 0.9966 |

**Takeaways**:
- On `historical_50k`, `rmatch (WCC)` matches `Splink 5.0`'s F1 (`0.8283` vs `0.8285`) while running **6.6× faster** (`8.9×` process wall-clock) with **10.1× lower Peak RSS**. Enabling `rmatch` anti-chaining lifts precision to **`0.9899`** (`+7.4` pts over `Splink 5.0`, `+6.5` pts over `rmatch WCC`), cutting false positives by **10.9×** (`1,938` vs `21,058`) at the cost of recall on sparsely blocked large clusters.
- On `febrl4`, `rmatch` runs **7.8× faster** with **17.5× lower Peak RSS**, cutting missed pairs in half (`11` FN vs `23` FN) with `0` FP (`F1 = 0.9989`).

---

## Suite 2 — Structured & Product M:N Linkage (`DBLP-ACM`, `DBLP-Scholar`, `Amazon-Google`)

Datasets (CC-BY-4.0, Leipzig University Database Group):
- **`DBLP-ACM`**: `2,616 × 2,294` bibliographic records (`2,224` true matches). `rmatch` uses a single uncorrelated `MongeElkan` comparison on `title`.
- **`DBLP-Scholar`**: `2,616 × 64,263` noisy bibliographic records (`5,347` true matches).
- **`Amazon-GoogleProducts`**: `1,363 × 3,226` dirty e-commerce products (`1,300` true matches). `rmatch` uses `MinHashLsh` with `stop_tokens` + `RelativeNumericTolerance` on `price`; `Splink 5.0` uses token `ArrayIntersectAtSizes` on title & description + `JaroWinkler` on title & manufacturer + relative numeric `CustomComparison` on `price_f`.

| Dataset | Engine | Time (s) | Peak RSS (MiB) | Cand. Recall @ review | Precision | Recall | F1 (`p≥0.85`) | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `DBLP-ACM` (2.6k × 2.3k) | `rmatch` | **0.35** | **9.7** | **0.9816** | 0.9005 | **0.9766** | 0.9370 | **0.9636** |
| `DBLP-ACM` (2.6k × 2.3k) | `Splink 5.0` | 1.18 *(wall 1.81)* | 220.8 | 0.9798 | **0.9571** | 0.9532 | **0.9552** | 0.9306 |
| `DBLP-Scholar` (2.6k × 64.3k) | `rmatch` | **0.74** | **48.6** | **0.8631** | **0.9429** | **0.7748** | **0.8506** | **0.8377** |
| `DBLP-Scholar` (2.6k × 64.3k) | `Splink 5.0` | 2.02 *(wall 2.72)* | 438.8 | 0.7152 | 0.9021 | 0.6202 | 0.7350 | 0.6803 |
| `Amazon-Google` (1.4k × 3.2k) | `rmatch` | 3.93 | **22.9** | **0.7692** | **0.3583** | **0.5785** | **0.4425** | **0.2705** |
| `Amazon-Google` (1.4k × 3.2k) | `Splink 5.0` | **2.75** *(wall 3.60)* | 296.5 | 0.4462 | 0.1662 | 0.1931 | 0.1786 | 0.0907 |

**Honest observations**:
- Replacing the correlated duplicate `title` rule with a single `MongeElkan` rule improved `rmatch` on both `DBLP-ACM` (`0.9260 → 0.9370`) and `DBLP-Scholar` (`0.8349 → 0.8506`, **+11.6 pts** over `Splink 5.0` at **9.0× lower RSS**).
- On `Amazon-Google`, native `MinHashLsh` (`stop_tokens`) + `RelativeNumericTolerance` lifted `rmatch` to **`F1 = 0.4425` / `PR-AUC = 0.2705`** vs fair `Splink 5.0`'s `0.1786` / `0.0907` (`+26.4` F1 pts, `3.0×` PR-AUC, `13×` lower RSS). Unstructured product text with missing manufacturers remains a natural target for optional hybrid vector embeddings ([Roadmap Tier C](roadmap.md)).

---

## Suite 3 — Cross-Script Cyrillic↔Latin Sanctions ER (`OpenSanctions pairs-20251209`)

Dataset: **`OpenSanctions pairs-20251209.json.gz`** (non-commercial research corpus, `755,540` total judged pairs), filtered to **Slice 3A**: strictly Cyrillic-vs-Latin judged pairs across **`42,638` unique entities** (`25,998` judged pairs: `23,386` positive, `2,612` hard negative). Metrics are computed strictly over judged pairs (`p ≥ 0.80`). Both `Splink 5.0` runs include a fair SQL skew guard (`COUNT(*) <= 500`) matching `rmatch`'s `max_block_size = 500`.

| Configuration | Time (s) | Peak RSS (MiB) | Cand. Recall @ review | Precision | Recall | F1 | PR-AUC | Hard-Neg Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rmatch` (out-of-the-box, `MongeElkan` + `AliasBestMatch`)** | 28.50 | **93.3** | **0.4726** | 0.9220 | **0.4593** | **0.6131** | **0.4643** | 0.6520 |
| `Splink 5.0` (raw + SQL skew guard) | 4.62 *(wall 20.52)* | 1,784.0 | 0.0188 | 0.8727 | 0.0103 | 0.0203 | 0.0174 | 0.9866 |
| `Splink 5.0` + Python translit + SQL skew guard | **2.12** *(wall 9.74)* | 1,031.4 | 0.3368 | **0.9476** | 0.2662 | 0.4156 | 0.3301 | 0.8683 |

**Takeaways**:
- Out-of-the-box with zero preprocessing scripts, `rmatch`'s native `kz_ru_lat` + `MongeElkan` + multi-valued `AliasKzRuLat`/`AliasBestMatch` achieves **`F1 = 0.6131` / `PR-AUC = 0.4643`** — beating raw `Splink 5.0` by **+59.3 F1 points** and beating `Splink 5.0` + hand-written Python transliteration by **+19.8 F1 points** while using **11.1× less Peak RSS** (`93.3 MiB` vs `1,031 MiB`).
- Speed/accuracy tradeoff: evaluating multi-valued `AliasBestMatch` over up to 16 aliases per entity increases scoring time (`28.5 s` vs `~2.2 s` for single-caption Jaro-Winkler at `F1 = 0.5168`) in exchange for `+9.6` F1 points on multilingual sanctions records.

---

## Suite 4 — Large-Scale Multi-Source Dedupe & Online `RMATCH01` (`MusicBrainz 200K` & `2M`)

Datasets (CC-BY-4.0, Leipzig University Database Group, 5 sources, exact `CID` ground-truth clusters):
- **`MusicBrainz 200K`**: `193,750` records, `100,000` true clusters (`162,500` true pairs).
- **`MusicBrainz 2M`**: `1,937,500` records, `1,000,000` true clusters (`1,625,000` true pairs).

> **Note on Splink 5.0 skew behavior**: Without manual SQL skew-filtering (`COUNT(*) <= 200`), `Splink 5.0` on `MusicBrainz 2M` explodes past **14 GiB RSS and 7+ minutes** on common 8-char title prefixes (`"introduc"`, `"symphony"`, `"untitled"`). The `Splink 5.0` runs below include an explicit SQL skew guard matching `rmatch`'s built-in `max_block_size = 200`.

### Batch Deduplication & Clustering (In-Memory & Out-of-Core `--external` vs `Splink 5.0`)

| Dataset | Engine / Mode | Time (s) | Throughput (rec/s) | Peak Private Heap (MiB) | Peak Total RSS (MiB) | Precision | Recall | Cluster F1 | False Positives |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MusicBrainz 200K` (194k) | `rmatch` (in-memory, EM) | **0.83** | **233,965** | 102.9 | 86.1 | **0.7574** | 0.3912 | **0.5159** | **20,360** |
| `MusicBrainz 200K` (194k) | `rmatch --external` (64 MiB, trained) | 1.07 *(+0.48s train)* | 181,245 | **16.3** | **48.2** | 0.5650 | 0.3643 | 0.4430 | 45,582 |
| `MusicBrainz 200K` (194k) | `Splink 5.0` (WCC + SQL skew guard) | 3.35 *(wall 4.08)* | 57,890 | 1,792.1 | 615.3 | 0.0801 | **0.5915** | 0.1411 | 1,103,376 |
| `MusicBrainz 2M` (1.94M) | `rmatch` (in-memory, EM) | **9.02** | **214,906** | 977.2 | 795.7 | **0.3569** | 0.3073 | **0.3303** | **899,781** |
| `MusicBrainz 2M` (1.94M) | `rmatch --external` (128 MiB, trained) | 24.62 *(+0.37s train)* | 78,690 | **189.1** | **412.6** | 0.3034 | 0.3220 | 0.3124 | 1,201,197 |
| `MusicBrainz 2M` (1.94M) | `Splink 5.0` (WCC + SQL skew guard) | 29.51 *(wall 32.38)* | 65,648 | 8,506.6 | 6,976.7 | 0.0000 | **0.5966** | 0.0000 | 154,343,006,500 |

- **Exact spill parity**: on `MusicBrainz 200K`, `rmatch dedupe --force-spill --memory-budget-mb 16` produced **identical TP and Cluster F1 (`0.5159`)** to in-memory execution.
- On **`MusicBrainz 2M`**, `rmatch` in-memory is **3.3× faster** (`9.02 s` vs `29.51 s`) with **8.8× lower Peak RSS**, while `rmatch --external` is also faster than `Splink 5.0` (`24.62 s` vs `29.51 s`) using **45.0× less private heap (`189 MiB` vs `8,507 MiB`)** and **16.9× less total RSS** while preventing WCC mega-cluster collapse (`1.2M` FP vs `154.3 billion` FP).

### Real-Time Streaming `RMATCH01` Index & Online Match Latency (`warm_hybrid`, Grouped Mixed Hit/Miss)

| Dataset | Streaming Build (s) | Build Peak Private / RSS (MiB) | `RMATCH01` File (MiB) | `HeaderOnly` Open (ms) | `warm_hybrid` (ms) | Online Match p50 (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MusicBrainz 200K` (194k) | 1.18 | **16.2** / 49.2 | 63.8 | 1.895 | 0.019 | **71.6** | 550.1 | 1,449.8 |
| `MusicBrainz 2M` (1.94M) | 24.84 | **189.4** / 412.9 | 625.1 | **0.274** | 0.018 | **181.5** | 1,798.8 | 3,094.7 |

---

## Suite 5 — 2M, 5M & 10M Head-to-Head Scale & Billion-Row Projection

### 5A. Head-to-Head on Identical 2M & 5M Cross-Script Person Parquets (`eval_open_datasets.py --suites 5`)

Deterministic synthetic Cyrillic/Latin person datasets (`72%` unique entities, `56%` of rows in 2-record duplicate clusters, `50%` cross-script Cyrillic↔Latin variants, `20%` missing phones, formatted `+7`/`8 (701)` phones) with exact ground-truth entity IDs. Both engines run on the exact same input Parquet; **`Splink 5.0` includes real DuckDB SQL Cyrillic→Latin transliteration on `full_name` & `city`, phone-10 normalization, and `COUNT(*) <= 200` skew guards**:

| Scale | Engine | Time (s) | Throughput (rec/s) | Peak Private Heap (MiB) | Peak Total RSS (MiB) | Precision | Recall | Cluster F1 | False Positives |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2,000,000** | **`rmatch --external` (256 MiB)** | **5.67** | **352,511** | **210.2** | **396.6** | **0.9517** | **1.0000** | **0.9752** | **28,433** |
| **2,000,000** | `Splink 5.0` (DuckDB + SQL translit) | 5.73 *(wall 6.50)* | 349,266 | 3,116.6 | 2,093.2 | 0.2850 | 0.9120 | 0.4343 | 1,281,100 |
| **5,000,000** | **`rmatch --external` (512 MiB)** | **17.72** | **282,175** | **552.7** | **972.9** | **0.8789** | **1.0000** | **0.9355** | **192,925** |
| **5,000,000** | `Splink 5.0` (DuckDB + SQL translit) | 20.72 *(wall 23.12)* | 241,312 | 7,724.9 | 6,411.6 | 0.1324 | 0.9219 | 0.2315 | 8,460,598 |

Streaming `RMATCH01` online index built directly from the same 2M and 5M Parquets (`rmatch build-index --external`):

| Scale | Streaming Build (s) | Build Peak Private / RSS (MiB) | `RMATCH01` File | `HeaderOnly` Open (ms) | `warm_hybrid` (ms) | Online Match p50 (µs) | p95 (µs) | p99 (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2,000,000** | 5.31 | **208.1** / 393.9 | 557.4 MiB | **0.265** | 0.018 | **86.7** | 222.6 | 256.1 |
| **5,000,000** | 18.56 | **553.0** / 1,100.8 | 1.35 GiB *(1,382.5 MiB)* | **0.239** | 0.036 | **114.6** | 336.4 | 648.6 |

- At **5M rows**, even when `Splink 5.0` is given full DuckDB SQL Cyrillic→Latin transliteration, `rmatch --external` runs **1.17× faster** (`17.72 s` vs `20.72 s`), uses **14.0× less private heap (`553 MiB` vs `7,725 MiB`)** and **6.6× less total RSS**, and beats Cluster F1 by **+70.4 points (`0.9355` vs `0.2315`)** with **43.9× fewer false positives**.

### 5B. Multi-Pass `rmatch bench --external` Stress Test (2M / 5M / 10M) & 1B Projection

Measured with `rmatch bench --external` (`seed = 42`, full multi-pass KZ/RU/Latin model with Equi + Sorted Neighborhood + IIN/BIN `cannot-link` vetoes, dirty transliterated/swapped/patronymic/typo duplicates, streaming `RMATCH01` with POD TF, and 200 mixed hit/miss grouped queries after warmup):

| Scale (Rows) | Budget (MiB) | Peak Private / RSS | Disk Ingest | Resolution (s / rec/s) | Precision / Recall / **F1** | Candidates / Scored | Streaming `RMATCH01` | Open / `warm_hybrid` | Grouped p50 / p99 |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **2,000,000** | 256 | **222.9** / 552.2 MiB | 3.98 s (502k/s) | 32.07 s (62.4k/s) | 0.9878 / 0.9987 / **0.9932** | 70.5M / 45.6M | 638.4 MiB (3.49 s) | **0.262 ms** / 0.02 ms | **138.0 µs** / 2.28 ms |
| **5,000,000** | 512 | **583.3** / 1,285.0 MiB | 12.91 s (387k/s) | 71.60 s (69.8k/s) | 0.9737 / 0.9982 / **0.9858** | 113.3M / 61.7M | 1.56 GiB (8.77 s) | **0.336 ms** / 0.04 ms | **164.0 µs** / 2.16 ms |
| **10,000,000** | 1,024 | **1.15** / 2.51 GiB | 27.77 s (360k/s) | 150.93 s (66.3k/s) | 0.9525 / 0.9977 / **0.9746** | 204.6M / 90.0M | **3.13 GiB** (17.99 s) | **0.374 ms** / 0.07 ms | **173.2 µs** / 4.92 ms |

- **Linear projection to `1,000,000,000` (1B) records** (within `RecordId(u32)`'s `4.29B` single-index ceiling):
  - **Index size**: `~272–313 GiB` single-file `RMATCH01` streamed sequentially to disk with zero full-file RAM buffer.
  - **`HeaderOnly` open**: `< 1 ms` (constant `O(sections)`, zero-copy POD TF sections `41`–`43`).
  - **Projected wall time**: `~1.0–4.5 hours` single-host depending on candidate density and NVMe bandwidth.

---

## `RMATCH01` Warmup Modes, `--emit-rgraph` & `rmatchd` Live HTTP Throughput

### Cold vs `warm_hybrid()` vs `warm()` (2M-Row `557.4 MiB` `RMATCH01` Index, 200 Grouped Queries)

| Mode | `HeaderOnly` Open (ms) | Warmup Time (ms) | RSS Δ After Warm (MiB) | RSS Δ After 200 Queries (MiB) | Match p50 (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cold` | 0.257 | 0.00 | **0.4** | **39.4** | 60.8 | 153.1 | 186.5 |
| `warm_hybrid()` | 0.230 | **0.02** | **0.4** | **39.4** | 56.9 | 141.7 | 197.4 |
| `warm()` | 0.222 | 18.44 | 92.4 | 117.2 | **43.4** | **97.5** | **126.1** |

- `warm_hybrid()` adds virtually zero startup latency (`0.02 ms`) and uses **3.0× less RSS** than `warm()`, while `warm()` prefaults hot blocking/TF/cluster sections to cut p50/p99 latency by ~25–35% when RAM is plentiful.

### Streaming `--emit-rgraph` (`RGRAPH01`) & `rmatchd` HTTP Service (`MusicBrainz 200K`)

- **`rmatch dedupe --external --out-index ... --emit-rgraph ...`** (`193,750` rows, `64 MiB` budget): completed end-to-end in **`1.98 s`** (`Peak Private 230.4 MiB`, `Peak RSS 265.1 MiB`), emitting an `84.34 MiB` `RGRAPH01` snapshot (`354,564` nodes, `244,282` edges, compressed Roaring/bitpacked `node.label_index` + `metadata.json`), verified via `rgraph inspect --verify` (`30` CRC32C sections in **`24.6 ms`**).
- **`rmatchd --warm-hybrid`** live HTTP/1.1 service (`MusicBrainz 200K`, `64.2 MiB` steady-state RSS):
  - `POST /v1/match` (8 concurrent keep-alive threads, 2,000 grouped requests): **`11,052 QPS`**, `p50 = 0.61 ms`, `p99 = 2.01 ms`.
  - `POST /v1/match/batch` (`100` records/request, `4,000` records): **`33,837 rec/s`**, batch `p50 = 2.58 ms`, `p99 = 12.22 ms`.

---

## Synthetic Dirty KZ/RU/Latin Accuracy, Spill Parity & DuckDB Head-to-Head (`eval_accuracy_and_perf.py`)

Measured with `--release` (`seed = 42`, cross-script Cyrillic/Latin transliteration, swapped names, patronymics, 1-char typos, 50% missing IINs, phone/date formatting noise):

| Records | EM (ms) | Resolve (ms) | Throughput (rec/s) | Peak RSS (MiB) | Precision | Recall | F1 | `RMATCH01` Size (MiB) | Online Match p50 (µs) | p99 (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 78.5 | 7.1 | 140,152 | 8.1 | 1.0000 | 0.9878 | **0.9939** | 0.32 | 25.6 | 492.9 |
| 10,000 | 36.2 | 29.9 | 334,646 | 31.5 | 1.0000 | 0.9675 | **0.9835** | 3.05 | 24.7 | 40.5 |
| 50,000 | 83.4 | 167.9 | 297,718 | 141.1 | 0.9999 | 0.9523 | **0.9755** | 15.12 | 72.1 | 113.5 |

- **Spill parity (`10,000` rows)**: `in-memory F1 = 0.9838` == `--force-spill F1 = 0.9838` (exact TP/FP/FN match); `--external F1 = 1.0000` (`11.6 MiB` RSS).
- **Identical `10,000`-row dirty KZ/RU/Latin CSV head-to-head**:
  - `rmatch dedupe --train-em`: `104.0 ms`, `9.8 MiB` RSS, **P=`1.0000` R=`1.0000` F1=`1.0000`**.
  - `DuckDB SQL` (raw Jaro-Winkler on phone-10): `11.3 ms`, P=`1.0000` R=`0.2069` F1=`0.3429`.
  - `DuckDB SQL` (+ SQL Cyrillic→Latin translit on phone-10): `37.5 ms`, P=`1.0000` R=`0.2559` F1=`0.4075`.

---

## Reproducing Locally

```bash
# 1. Build release CLI, FFI shared library, and rmatchd service
cargo build --locked --release -p rmatch-cli -p rmatch-ffi -p rmatch-service

# 2. Multi-million-row external-memory stress benchmark (2M / 5M / 10M)
./target/release/rmatch bench --external --records 2000000 --memory-budget-mb 256 --queries 200
./target/release/rmatch bench --external --records 5000000 --memory-budget-mb 512 --queries 200
./target/release/rmatch bench --external --records 10000000 --memory-budget-mb 1024 --queries 200

# 3. Synthetic KZ/RU/Lat accuracy + spill parity + identical-CSV DuckDB SQL baseline
python benchmarks/eval_accuracy_and_perf.py

# 4. Full 5-suite open-dataset & 2M/5M scale benchmark vs Splink 5.0
pip install splink==5.0.0 duckdb pyarrow pandas psutil
python benchmarks/eval_open_datasets.py \
  --data-dir /tmp/er-datasets \
  --download \
  --suites 1,2,3,4,5 \
  --out-json /tmp/er-datasets/results.json
```
