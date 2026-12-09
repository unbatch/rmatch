# Model & CLI Reference

This reference covers the declarative `model.toml` schema (blocking rules, normalizers, Fellegi-Sunter comparators, `cannot-link` vetoes, Golden Record survivorship, anti-chaining, and `RGRAPH01` export options) and all 10 commands of the `rmatch` CLI.

---

## 1. Supported Input & Output Formats

`rmatch` detects tabular file formats by extension:

| Extension | Input (Read) | Output (Write) | Multi-File Glob (`--external`) |
|---|---|---|---|
| `.parquet` / `.pq` | Streaming Apache Parquet | ZSTD-compressed Apache Parquet | Yes (`data/part_*.parquet`) |
| `.csv` | RFC-4180 CSV (header row) | RFC-4180 CSV | Yes (`data/*.csv`) |
| `.tsv` | Tab-separated values | Tab-separated values | Yes (`data/*.tsv`) |
| `.jsonl` / `.ndjson` | Line-delimited JSON objects | Line-delimited JSON objects | Yes (`data/*.jsonl`) |

- In `--external` mode, `--input` accepts a single file, a comma-separated list of paths, or a glob pattern (`data/2026/*.parquet`). All matching files are sorted deterministically and ingested sequentially into the disk-backed `ExternalRecordStore`.
- For sparse JSONL inputs, `rmatch` peeks up to 1,024 lines and unions all columns referenced by `model.toml` so columns omitted on line 1 are never dropped.

---

## 2. Declarative `model.toml` Schema

### Top-Level Fields

```toml
name = "kz_entities_v1"
link_mode = "dedupe"                    # "dedupe" (default) | "link_only"
id_column = "id"                        # optional; defaults to "id" or synthetic "rec_<n>"
display_column = "name"                 # column shown in reports, Explorer UI, and RGRAPH01
prior_lambda = 0.002                    # prior match probability P(M) in (0, 1); default 0.001
match_threshold = 0.85                  # posterior probability floor for Match / clustering
review_threshold = 0.50                 # posterior probability floor for PossibleMatch
anti_chaining = true                    # local Correlation Clustering refinement over WCC
anti_chaining_cut_threshold = 0.65      # edge probability below which cluster splits are favored
anti_chaining_missing_edge_penalty = 0.10  # repulsion penalty for unobserved edges (>= 0.0)
rgraph_attribute_columns = ["iin_bin", "phone"]  # shared Attribute nodes in --emit-rgraph
rgraph_emit_cannot_link = false         # emit CANNOT_LINK edges for vetoed pairs in --emit-rgraph
```

If `--model` is omitted on CLI commands, `rmatch` auto-generates a model from the input schema (`ModelSpec::auto_from_columns`) using built-in heuristics for common ID, name, DOB, phone, email, and city columns.

### Built-In Presets (Rust & Python)

- **`person_global`** (`Model.person_global()`): international person resolution (`first_name` ↔ `surname` with `swap_column`, `dob`, `email`).
- **`person_kz`** (`Model.person_kz()`): KZ/RU/Latin cross-script person resolution with strict mod-11 `iin_bin` `cannot-link` veto, Cyrillic↔Latin folding, and phonetic/phone/DOB blocking.
- **`company`** (`Model.company()`): organization resolution with `opf_strip` (`ТОО`/`ЖШС`/`LLP`/`ООО`/`LLC`/`JSC`/`GmbH`/`Ltd`), `minhash_lsh` + `monge_elkan`, and legal registration / BIN veto.
- **`product`** (`Model.product()`): catalog/SKU resolution with `id_alnum`, `minhash_lsh`, `cosine_trigram`, and `relative_numeric_tolerance` on price.

---

## 3. Normalizers (`normalizer`)

All 13 built-in normalizers run natively in Rust (and are exposed in Python, Go, C-ABI, and WASM):

| Mode | Behavior | Typical Use |
|---|---|---|
| `none` | Trims leading/trailing whitespace only | Pre-normalized exact IDs |
| `lower_trim` | Lowercase + collapse internal whitespace (default) | General strings, codes, countries |
| `ascii_fold` | Lowercase, strip Latin diacritics, keep ASCII `[a-z0-9 ]` | European names, titles, addresses |
| `kz_ru_lat` | Cross-script Cyrillic (RU + KZ `әғқңөұүһі`) ↔ Qazaq Latin ↔ ICAO/SWIFT canonical Latin | Multilingual person/org names, cities |
| `phonetic` | Post-transliteration KZ/RU/Latin phonetic code (Double Metaphone-inspired) | Fuzzy name blocking (`prefix_len = 6`) |
| `opf_strip` | Strips legal entity forms (`ТОО`, `ЖШС`, `LLP`, `АО`, `АҚ`, `JSC`, `ООО`, `LLC`, `Inc`, `Ltd`, `GmbH`, etc.) + `kz_ru_lat` | Company / counterparty resolution |
| `name_tokens` | `kz_ru_lat` + strips KZ/RU patronymics (`-ұлы`, `-қызы`, `-ович`, `-овна`, `-евич`, `-евна`) + sorted unique tokens | Order-invariant person name matching |
| `phone` | Digits only; folds KZ/RU `87...` → `77...` | Phone blocking (`suffix_len = 7` or `10`) and comparison |
| `date` | Parses common formats (`YYYY-MM-DD`, `DD.MM.YYYY`, `DD/MM/YYYY`, `YYYYMMDD`) into canonical `YYYY-MM-DD` | Birth dates, registration dates |
| `iin_bin` | Extracts 12-digit Kazakhstan IIN/BIN digits | Exact IIN/BIN blocking & mod-11 check |
| `email` | Lowercase, trim, strips `+tag` and folds Gmail dots in the local part | Customer/user email matching |
| `id_alnum` | Uppercase ASCII alphanumeric characters only (`[A-Z0-9]`) | Passport, IBAN, LEI, INN, SKU, registration numbers |
| `alias_kz_ru_lat` | Parses `\|`-separated strings or JSON string arrays and applies `kz_ru_lat` to each alias | Sanctions/PEP multi-alias columns |

---

## 4. Blocking Rules (`[[blocking]]`)

Blocking passes generate candidate pairs before Fellegi-Sunter scoring. Multiple passes are unioned and deduplicated automatically across passes; any bucket exceeding `max_block_size` is dropped (preventing quadratic blowups on dirty values like `"unknown"` or `"1900-01-01"`), with skew warnings when >5% of records fall into dropped buckets.

### 4.1 Composite Equality (`kind = "equi"`)

```toml
[[blocking]]
kind = "equi"
name = "phone_dob"
max_block_size = 200
fields = [
  { column = "phone", normalizer = "phone", suffix_len = 10 },
  { column = "dob", normalizer = "date", prefix_len = 4 },  # birth year YYYY
]
```

Optional field keys:
- `prefix_len`: take first `N` Unicode characters of the normalized value.
- `suffix_len`: take last `N` Unicode characters of the normalized value.
- `stop_tokens`: array of high-frequency tokens stripped before keying (e.g. `["limited", "trading", "group"]`).

### 4.2 Sorted Neighborhood Method (`kind = "sorted_neighborhood"`)

Sorts records lexicographically by normalized key and pairs each record with the next `window` neighbors. In `--external` mode, uses a true external k-way merge-sort with zero full-dataset RAM allocation.

```toml
[[blocking]]
kind = "sorted_neighborhood"
name = "snm_name"
column = "name"
normalizer = "kz_ru_lat"
window = 8
max_block_size = 500
stop_tokens = ["unknown", "n/a"]
```

### 4.3 MinHash LSH Banding (`kind = "minhash_lsh"`)

Hashes character `shingle_k`-grams into `num_hashes` MinHash signatures split across `bands` LSH bands (`num_hashes` must be divisible by `bands`). Ideal for noisy titles, products, and company names.

```toml
[[blocking]]
kind = "minhash_lsh"
name = "lsh_company_name"
column = "name"
normalizer = "opf_strip"
num_hashes = 32
bands = 8
shingle_k = 3
max_block_size = 500
stop_tokens = ["group", "holding", "international"]
```

---

## 5. Fellegi-Sunter Comparisons (`[[comparisons]]`)

Each comparison rule evaluates one normalized attribute between two candidate records and maps the resulting similarity (or distance) into ordered discrete levels from strongest match to the catch-all `else` level (`threshold` omitted).

```toml
[[comparisons]]
name = "first_name"
column = "first_name"
swap_column = "last_name"            # optional: catches first_name <-> last_name swaps
normalizer = "kz_ru_lat"
comparator = "jaro_winkler"
levels = [
  { label = "exact", threshold = 0.999, m = 0.72, u = 0.002, tf_adjustment = true, tf_weight = 0.85 },
  { label = "high",  threshold = 0.88,  m = 0.18, u = 0.008 },
  { label = "else",                     m = 0.10, u = 0.990 },
]
```

### Comparators (`comparator`)

| Comparator | Metric Type | Description |
|---|---|---|
| `exact` | Similarity (`1.0` / `0.0`) | Exact normalized string equality |
| `jaro` | Similarity `[0, 1]` | Jaro string similarity |
| `jaro_winkler` | Similarity `[0, 1]` | Jaro-Winkler with prefix boost (stack-buffered fast path for strings `<= 128` chars) |
| `damerau_levenshtein` | Similarity `[0, 1]` | Normalized OSA Damerau-Levenshtein (`1 - dist / max_len`), catching transpositions |
| `jaccard_tokens` | Similarity `[0, 1]` | Whitespace token set Jaccard overlap |
| `cosine_trigram` | Similarity `[0, 1]` | Character 3-gram cosine similarity |
| `monge_elkan` | Similarity `[0, 1]` | Symmetric Monge-Elkan soft token matching with initial-aware scoring (`"A."` matches `"Akhmetov"`) |
| `alias_best_match` | Similarity `[0, 1]` | Best pairwise `max(jaro_winkler, monge_elkan)` score across multi-valued aliases (`alias_separator`, default `"\|"`) |
| `iin_bin` | Similarity (`1.0` / `0.0`) | Strict mod-11 Kazakhstan 12-digit IIN/BIN check (1-bit precomputed bitset in hot loop) |
| `numeric_tolerance` | Distance (`<= threshold`) | Absolute difference `\|a - b\| <= threshold` |
| `relative_numeric_tolerance` | Distance (`<= threshold`) | Relative difference `\|a - b\| / max(\|a\|, \|b\|, 1e-12) <= threshold` |
| `date_tolerance_days` | Distance (`<= threshold`) | Calendar day difference `\|date(a) - date(b)\| <= threshold` |
| `geo_haversine_km` | Distance (`<= threshold`) | Great-circle Haversine distance in km for `"lat,lon"` strings |

### Special Comparison Features

- **Term Frequency (`tf_adjustment = true`, `tf_weight = 0.0..1.0`)**: scales the match weight for common values down and rare values up using the dataset's exact token/value frequency table.
- **Hard `cannot-link` Vetoes**:
  - Set `cannot_link_on_mismatch = true` on `iin_bin` (or `exact` ID columns): when both records carry **distinct valid non-empty IDs**, the pair is immediately vetoed (`decision = "vetoed"`, `probability = 0.0`) and prevented from merging even transitively through a third record during WCC clustering.
  - Or set `cannot_link = true` on an individual level (e.g., `else` on a strict gender/entity-type column).
- **Cross-Column Swap (`swap_column`)**: evaluates `max(sim(left.col, right.col), min(sim(left.col, right.swap), sim(left.swap, right.col)))`, catching swapped `first_name` / `surname` fields cleanly.
- **Model Diagnostics (`ModelSpec::diagnostics()`)**: warns when multiple comparison rules target the same column (risking double-counted conditional-independence evidence) or when a rule sets `swap_column` equal to its own `column`.

---

## 6. Golden Record Survivorship (`[survivorship.<col>]`)

Controls how each column value is selected when synthesizing one canonical Golden Record per resolved cluster:

| Strategy | TOML Syntax | Rule |
|---|---|---|
| `most_frequent` (default) | `{ strategy = "most_frequent" }` | Most common non-empty value (ties broken by longest, then lexicographically) |
| `longest` | `{ strategy = "longest" }` | Longest non-empty string (ideal for full names/addresses) |
| `most_complete` | `{ strategy = "most_complete" }` | Value from the cluster member with the most populated fields |
| `source_priority` | `{ strategy = "source_priority", sources = ["registry", "crm", "leads"] }` | First non-empty value in explicit source priority order |
| `first` | `{ strategy = "first" }` | First non-empty value in deterministic `RecordId` order |

---

## 7. Complete CLI Reference

All 10 commands of `rmatch`:

### `rmatch train` — Multi-Pass EM & Semi-Supervised Training
```bash
rmatch train --input <FILE_OR_GLOB> [--model <MODEL.toml> | --preset <NAME>] --out <TRAINED.toml> \
  [--labels <PAIRS.csv>] [--em-iters 25] [--sample-pairs 20000] [--memory-budget-mb 512]
```
- Estimates `u` probabilities via random pair sampling (`--sample-pairs`) and `m` probabilities via Multi-Pass Expectation-Maximization (holding each blocking pass's columns fixed while updating the others).
- **Semi-supervised mode (`--labels pairs.csv`)**: accepts a CSV with columns `left_id,right_id,is_match` (or `label` in `{1,0,true,false}`), anchors EM with labeled ground truth, reports `validation_f1`, and calibrates `match_threshold` automatically.

### `rmatch dedupe` — Batch Deduplication (In-Memory & `--external`)
```bash
rmatch dedupe --input <FILE_OR_GLOB> [--model <MODEL.toml> | --preset <NAME>] [--dataset <TAG>] \
  [--external] [--spill-dir <DIR>] [--threads <N>] \
  [--out-clusters <PATH>] [--out-pairs <PATH>] [--out-golden <PATH>] \
  [--out-index <PATH.rmatch>] [--emit-rgraph <PATH.rgraph>] [--report <PATH.html>] \
  [--memory-budget-mb 512] [--force-spill] [--train-em]
```
- Outputs:
  - `--out-clusters`: `record_id`, `record_key`, `source`, `cluster_id`, `cluster_size`, `cluster_confidence`.
  - `--out-pairs`: `left_id`, `right_id`, `left_key`, `right_key`, `match_weight`, `match_probability`, `vetoed`.
  - `--out-golden`: canonical Golden Record per cluster — CSV/TSV/Parquet columns `cluster_id`, `member_count`, `confidence`, plus all input columns resolved via survivorship (JSONL outputs the full `GoldenRecord` object including `member_ids`, `fields`, and `lineage`).
  - `--out-index`: single-file `RMATCH01` binary index (streamed directly to disk in `--external` mode).
  - `--emit-rgraph`: single-file `RGRAPH01` binary graph for `rgraph` (2-pass streaming CSR in `--external` mode).
  - `--report`: self-contained air-gapped HTML report.
- Note: `--external` and `--train-em` are mutually exclusive by design (fail-fast): run `rmatch train` on a sample first, then pass `--model trained.toml` to `rmatch dedupe --external`.

### `rmatch link` — Cross-Source Record Linkage
```bash
rmatch link --left <FILE> --right <FILE> [--left-source <NAME>] [--right-source <NAME>] \
  [--model <MODEL.toml> | --preset <NAME>] [--dataset <TAG>] \
  [--out-pairs <PATH>] [--out-clusters <PATH>] [--out-golden <PATH>] \
  [--out-index <PATH.rmatch>] [--emit-rgraph <PATH.rgraph>] [--report <PATH.html>] \
  [--memory-budget-mb 512] [--force-spill] [--train-em]
```
Forces `link_mode = "link_only"` so only cross-source pairs (`left` × `right`) are scored and linked.

### `rmatch build-index` — Build Standalone `RMATCH01` Index
```bash
rmatch build-index --input <FILE_OR_GLOB> [--model <MODEL.toml> | --preset <NAME>] --out <INDEX.rmatch> \
  [--dataset <TAG>] [--external] [--spill-dir <DIR>] [--memory-budget-mb 512] \
  [--force-spill] [--train-em]
```
Compiles input records directly into a single CRC32C-verified `RMATCH01` file ready for `rmatchd`, `rmatch match`, `rmatch-mcp`, Python, Go, C, or WASM.

### `rmatch match` — Real-Time CLI & Streaming JSONL Matching
```bash
rmatch match --index <INDEX.rmatch> [--record '<JSON>' | --input <JSONL>] \
  [--top-k 10] [--min-prob 0.5] [--group-by-cluster] \
  [--warm-hybrid | --warm] [--trusted-open]
```
- Pass `--record '{...}'` for a single query, `--input queries.jsonl` for a file, or omit both to stream JSONL records from `stdin` (emitting one JSON result line per input record).
- `--group-by-cluster` deduplicates hits by `cluster_id`, returning the highest-scoring member per resolved entity.

### `rmatch eval` — Exact `O(N)` Quality Evaluation
```bash
rmatch eval --clusters <CLUSTERS.csv|parquet|jsonl> --truth <TRUTH.csv|parquet|jsonl> \
  [--id-col record_key] [--cluster-col cluster_id] \
  [--truth-id-col id] [--truth-entity-col entity_id] [--json]
```
Computes exact `O(N)` **Pairwise Precision / Recall / F1** (via contingency table) and **B-cubed Precision / Recall / F1** against ground-truth cluster labels, scaling cleanly to millions of rows.

### `rmatch inspect` — Inspect & Verify `RMATCH01` Index
```bash
rmatch inspect <INDEX.rmatch> [--verify | --trusted-open] [--json]
```
Prints index provenance (dataset, record/cluster counts, mapped file bytes, blocking keys/postings/4 KiB fences), open time, model name, columns, sources, and cluster summary (text or `--json`). `--verify` runs full `VerifyMode::Full` CRC32C checks over all sections.

### `rmatch explain` — Waterfall JSON Explainability
```bash
# Two indexed records (uses index TF dictionary)
rmatch explain --index <INDEX.rmatch> --left <KEY_OR_ID> --right <KEY_OR_ID> [--trusted-open]

# Two ad-hoc JSON records
rmatch explain [--model <MODEL.toml> | --preset <NAME>] --record-a '<JSON>' --record-b '<JSON>'
```
Outputs the complete additive log2-odds Waterfall breakdown (`prior_log2_odds`, per-rule `bayes_factor_log2`, `tf_adjustment_log2`, `cumulative_log2_odds`, `veto_reason`, `match_probability`, `decision`).

### `rmatch report` — Generate Air-Gapped HTML Report
```bash
rmatch report --index <INDEX.rmatch> --out <REPORT.html> [--trusted-open]
```
Generates a standalone HTML audit report from an existing `RMATCH01` index (zero external scripts, stylesheets, or network calls).

### `rmatch bench` — Built-In Synthetic Benchmark
```bash
rmatch bench [--records 10000] [--seed 42] [--queries 200] [--memory-budget-mb 512] \
  [--external] [--spill-dir <DIR>] [--skip-index] [--force-spill] [--train-em] [--json]
```
Runs reproducible dirty KZ/RU/Latin synthetic ER benchmarks (both in-memory and `--external` multi-million-row mode), reporting ingest throughput, resolution latency, Precision/Recall/F1, `RMATCH01` build size/time, `HeaderOnly` open latency, and online query `p50`/`p95`/`p99`.

---

## 8. Tuning `--external` for 100M–1B+ Rows

1. **Mount fast local NVMe for `--spill-dir`**: external SNM runs, radix TF buckets, 1024-way blocking partitions, and `scored_pairs.bin` stream sequentially through `--spill-dir`.
2. **Set `--memory-budget-mb` to ~15–25% of host RAM** (e.g., `256–512` on an 8–16 GiB host, `2048–4096` on a 64 GiB host): leaves plenty of OS page cache for `mmap`-backed `ExternalRecordStore` columns while keeping private heap tightly bounded.
3. **Train EM on a representative sample first**: run `rmatch train --input shard_001.parquet --out trained.toml`, inspect `ModelSpec::diagnostics()`, then run `rmatch dedupe --external --input "shards/*.parquet" --model trained.toml`.
4. **Guard skewed keys**: set `max_block_size` (typically `200–1000`) and `stop_tokens` on every blocking rule so high-frequency dirty values never dominate pair scoring.
5. **Serve large indexes with `--warm-hybrid --trusted-open`**: keeps `< 1 ms` startup on `100+ GiB` `RMATCH01` files by prefaulting only the compact 4 KiB page-fence table and zero-copy POD TF metadata while advising `MADV_RANDOM` on cold payload blobs.
