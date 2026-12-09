# `rmatch` Architecture

`rmatch` is a single-binary probabilistic Entity Resolution & Record Linkage engine designed for bounded-RAM batch resolution up to **billion-row scale** (`RecordId(u32)` ceiling `4.29B` records), sub-millisecond read-only real-time matching (`RMATCH01` zero-copy `mmap` index with POD TF dictionaries), and rich streaming graph snapshot emission to [`unbatch/rgraph`](https://github.com/unbatch/rgraph) (`RGRAPH01`).

---

## 1. Columnar Storage, External Record Store & Multi-File Streaming Ingest

### In-Memory `RecordTable` (`crates/rmatch-core/src/storage.rs`)

Records are assigned dense sequential IDs `RecordId(u32)` (`0..N`) and stored column-wise rather than as `Vec<HashMap<String, String>>`:

- Each column is a flat `StringColumn` (`blob: Vec<u8>` + `offsets: Vec<u64>`), keeping per-field offset overhead to `8 B` plus raw UTF-8 bytes with zero per-cell heap allocations and support for `> 4 GiB` columns.
- External string keys (`record_key`) and source labels (`SourceId(u16)`) are stored in parallel compact arrays.
- Before EM training, blocking, scoring, and `RMATCH01` serialization, `NormalizedColumns::build` materializes one pre-normalized `StringColumn` per `ComparisonRule`, a compact **1-bit `valid_iin_bits` bitset** (`N / 8` bytes) for `IinBin` rules (eliminating per-pair mod-11 re-parsing in hot loops), and optional cross-column `swap_column` references in parallel across CPU cores (`N >= 8,192`).

### Billion-Row `ExternalRecordStore` (`crates/rmatch-core/src/external.rs`)

When `--external` is enabled (`rmatch dedupe --external` / `rmatch build-index --external`), **no full `RecordTable` is ever held in RAM**:

- `ExternalRecordStoreBuilder` streams rows directly from multi-file/glob inputs into flat temporary columnar files on disk (`raw_col_*.blob`/`.off`, `norm_col_*.blob`/`.off`, `keys.blob`/`.off`, `sources.bin`, plus `valid_iin` bitsets).
- On `finish()`, files are mapped read-only via `Region<T>` (`mmap`) with `MADV_RANDOM` so the OS kernel evicts cold pages automatically under memory pressure.
- Struct drop ordering places `_work_dir: Arc<TempWorkDir>` last on every handle holding mappings so all `mmap` handles unmap cleanly before temp directory cleanup (required on Windows and clean on Linux/macOS).

### Multi-File / Glob Streaming Ingest & Export (`crates/rmatch-io/src/lib.rs`)

- **Multi-file & Glob Expansion (`expand_input_paths`)**: accepts comma-separated paths, directories, and `*`/`?` glob patterns across heterogeneous CSV, TSV, JSONL, and Parquet shards, streaming directly into `ExternalRecordStoreBuilder` (`ingest_paths_to_external`) after schema discovery (`peek_schema_columns`).
- **CSV / TSV**: 64 KiB `BufReader` byte-level RFC-4180 state machine (`CsvStreamReader`) with UTF-8 BOM stripping, quoted fields, doubled `""` escapes, `\r\n`/`\n`/`\r` endings, embedded newlines, `MAX_CSV_ROW_BYTES` (`64 MiB`), `MAX_CSV_FIELDS` (`16,384`), and deterministic duplicate column disambiguation.
- **JSONL**: bounded line-by-line `BufReader` streaming (`MAX_JSONL_LINE_BYTES = 16 MiB`) with UTF-8 BOM stripping and empty `[]`/`{}` mapped to `""`.
- **Parquet / Arrow**: streaming `ParquetRecordBatchReader` (`8,192`-row batches, pre-allocation capped at `1M` rows against crafted metadata) and zero-copy Arrow C Data Interface (`__arrow_c_stream__` in `rmatch-py`) via `append_record_batch`, with zero-allocation UTF-8 fast paths and bounds-/depth-checked `DictionaryArray<*>` columns.
- **Chunked ZSTD Parquet & Streaming External Export**: `write_clusters*`, `write_pairs*`, and `write_golden_records*` stream Parquet output in `65,536`-row ZSTD-compressed row groups directly from `ExternalClusterResult` / `ExternalScoredPairs` / `stream_golden_records`.

---

## 2. Normalization, Similarity & Cross-Column Comparisons (`normalize.rs`, `similarity.rs`)

Built-in normalizers target dirty global and multilingual records without external dictionaries:

- **`kz_ru_lat`**: lowercases, strips Unicode combining marks (NFD accents and Turkish `İ` `U+0130`), and folds Kazakh (`Ә Ө Ү Ұ Қ Ғ Ң Һ І`), Russian, Ukrainian/Belarusian (`Є Ї Ґ Ў`), Qazaq Latin 2021, and ICAO/SWIFT/GOST transliterations into canonical ASCII.
- **`phonetic`**: KZ/RU/Latin consonant-skeleton phonetic encoder for typo- and transcription-tolerant blocking.
- **`name_tokens`**: order- and patronymic-invariant person name normalization.
- **`opf_strip`**: strips KZ/RU/UK/EU/Global legal forms (`ТОО`/`ЖШС`/`LLP`, `АО`/`JSC`/`OJSC`/`PJSC`/`CJSC`, `ООО`/`ТОВ`/`LLC`/`GmbH`/`ИП`/`КХ`, plus full Russian & Kazakh OPF words).
- **`iin_bin` & `validate_iin_bin`**: validates official two-pass mod-11 Kazakhstan 12-digit IIN/BIN check digits and extracts birth date, century, and gender. Invalid or dummy IDs (`000000000000`, `111111111111`) are treated as null in `ComparatorKind::IinBin`.
- **`email`**: lowercases, strips Gmail dot/plus aliases (`Alice.Smith+promo@GMAIL.COM` → `alicesmith@gmail.com`) and standard `+tag` sub-addressing.
- **`id_alnum`**: strips punctuation/whitespace and uppercases alphanumeric identifiers (`AB-123 / 456` → `AB123456`) for passports, VINs, SKUs, and tax IDs.
- **`alias_kz_ru_lat`**: parses JSON string arrays (`["Нұрлан", "Nurlan"]`) or `|`-delimited multilingual alias lists, folds via `kz_ru_lat`, sorts, and deduplicates into canonical `|`-joined form.
- **`phone` / `date` / `ascii_fold` / `lower_trim` / `none`**: KZ/RU phone normalization, multi-format ISO/EU/US date parsing, and combining-mark-safe ASCII folding.

Comparators include `exact`, `jaro`, `jaro_winkler`, `damerau_levenshtein` (stack-allocated scratch fast paths for strings `<= 128` chars in `similarity.rs`), `jaccard_tokens`, `cosine_trigram`, `monge_elkan` (symmetric initial-aware soft token alignment), `alias_best_match` (best-of-pair similarity across multi-valued alias strings with configurable `alias_separator`), `numeric_tolerance` (English thousands & European decimal aware), `relative_numeric_tolerance` (`|a - b| / max(|a|, |b|, 1e-12)`), `date_tolerance_days`, `geo_haversine_km`, and `iin_bin`.

- **Cross-column `swap_column`**: any `ComparisonRule` can declare `swap_column = "last_name"` (e.g., `first_name` ↔ `last_name`), evaluating `max(sim(left.col, right.col), min(sim(left.col, right.swap), sim(left.swap, right.col)))` with zero column duplication.
- **Built-in domain presets & diagnostics**: `ModelSpec::default_person_global()`, `default_person_kz()`, `default_company()`, `default_product()`, and `ModelSpec::diagnostics()` flagging correlated comparisons referencing the same column or weak blocking configurations.

---

## 3. Bounded-RAM Multi-Pass Blocking, External SNM & 1024-Partition Spill (`blocking.rs`, `external.rs`)

Candidate generation runs declarative `BlockingRule` passes (`Equi`, `SortedNeighborhood`, `MinHashLsh`) under `--memory-budget-mb`:

- **Stop-token / IDF-aware blocking**: `BlockingField::stop_tokens`, `SortedNeighborhood::stop_tokens`, and `MinHashLsh::stop_tokens` strip high-frequency noise tokens (e.g., `"llc"`, `"inc"`, `"limited"`, `"group"`) before hashing, sorting, or shingling.
- **Skew telemetry & recall warnings**: oversized blocks exceeding `max_block_size` are skipped, tracked per pass (`records_dropped_skew`), and trigger a diagnostic warning in `BlockingStats::warnings` whenever >5% of records are dropped.
- **Zero-clone index sort & true external k-way merge-sort for SNM**: in-memory SNM sorts compact `u32` indices without cloning keys; when spilling or in `--external` mode, `run_snm_pass_external` produces sorted runs under budget and merges them via multi-level k-way merge (fan-in capped at 128 FDs), recording a disk-backed `u32` rank mmap for prior-pass dedup.
- **Adaptive 1024-partition bounded-FD spill (`SpillPartitions`)**: `choose_partition_count` scales up to `1024` partitions while automatically switching to a 2-level coarse→fine fan-out whenever logical partitions exceed `MAX_OPEN_SPILL_FDS = 128` (preventing `EMFILE` under Linux `ulimit -n 1024`).
- **Multi-threaded spilled partition scoring**: independent spill partitions are scored in parallel across cores (`score_candidate_pairs_spilled_parallel` and `run_external_resolution`) using `CompiledScorer`, streaming scored pairs in 8,192-pair (~160 KiB) worker chunks directly to disk (`scored_pairs.bin`) so peak worker RAM stays `O(threads)`.
- **Billion-row-safe O(1)-RAM canonical dedup (`ExternalPriorPass`)**: instead of holding `8 * N` heap `PassSignature` arrays per pass, external mode recomputes prior `Equi`/`MinHashLsh` keys on-the-fly from the mmap'd `ExternalRecordStore` (retaining only `skewed_keys` in RAM) and consults the file-backed `u32` rank mmap for prior SNM passes.

---

## 4. `CompiledScorer`, Semi-Supervised EM & Radix External TF (`scoring.rs`, `external.rs`)

### Hot-Loop `CompiledScorer` & Waterfall Explainability

For each candidate pair `(u, v)` and `ComparisonRule` `c`:

```text
prior_weight = log2(lambda / (1 - lambda))
level_weight = log2(m_{c,l} / u_{c,l})
total_weight = prior_weight + sum_c (level_weight_c + tf_delta_c)
match_prob   = 1 / (1 + 2^(-total_weight))
```

- **`CompiledScorer`**: precomputes `base_bf[rule][level] = log2(m / u)`, per-rule `has_tf` flags, and `review_log2_odds = prob_to_log2_odds(review_threshold)` once per run. Pairs below `review_log2_odds` are rejected directly in log2-odds space without calling `f64::powf`.
- **Singleton-pruned TF & `ExternalTfDict`**: in-memory `TfTable` and radix-partitioned disk-spilled `ExternalTfDict` prune singleton keys (`count <= 1`) and serve lookups uniformly via `TfColRef::{Map, Pod}` (binary search over zero-copy mmap'd `Region<u64>`/`Region<u32>`).
- **Semi-supervised Multi-Pass EM (`train_em_with_norm`)**: accepts optional `EmConfig::labeled_pairs` (`--labels pairs.csv`) with configurable `labeled_weight`, anchoring `m`/`u` estimates and returning `TrainReport::{validation_f1, calibrated_threshold}`.

---

## 5. File-Backed Afforest WCC, Anti-Chaining & Streaming Golden Records (`cluster.rs`, `external.rs`)

1. **Afforest WCC**: positive edges (`!vetoed && probability >= match_threshold`) are grouped via lock-free parallel Afforest union-find (`4 * N` bytes; automatically switches to file-backed `MmapMut` in `cluster_external` whenever `4 * N > budget / 2`).
2. **Bounded-RAM `cannot-link` filtering**: in `cluster_external`, Pass 1 unions only positive edges; Pass 2 records `cannot-link` vetoes **only** when both endpoints land in the same multi-record WCC component (`ra == rb`), preventing millions of unrelated cross-entity vetoes from consuming RAM. Multi-record membership is tracked in a compact 1-bit `multi_bits: Vec<u64>` (`N / 8` bytes).
3. **Transitive `cannot-link` harvesting & Local Anti-Chaining Correlation Clustering**: refines multi-record components in parallel across CPU cores via greedy anchor init, single-node moves, positive-cut merges, and **2-way negative-cut bisection** (with neutral `0.0` intra-source weight in `LinkMode::LinkOnly`).
4. **Streaming Golden Records (`stream_golden_records`)**: synthesizes canonical `GoldenRecord`s (`most_frequent`, `longest`, `most_complete`, `source_priority`, `first`) with provenance lineage directly from `ExternalRecordStore` + `ExternalClusterResult`, writing chunked Parquet/CSV/JSONL with constant RAM.

---

## 6. Streaming `RMATCH01` Writer, Zero-Copy POD TF & `warm_hybrid` (`index.rs`, `region.rs`)

`RMATCH01` persists a complete read-only matching index in one 64-byte-aligned little-endian file written atomically via unique `.tmp` + rename. `StreamingRmatchWriter` (`write_rmatch01_streaming`) streams every section directly to disk with a running Castagnoli CRC32C and backfills the header + section directory via `Seek` — **zero giant `Vec<u8>` buffer in RAM**.

### Sections & Zero-Copy Serving

| Group | Sections (`SectionKind`) | Role |
|---|---|---|
| Model & Legacy TF | `ModelSection (1)`, `TfDictSection (2)` | Validated `ModelSpec`, column/source names, and backward-compatible binary TF dictionary |
| **Zero-Copy POD TF (optional)** | `TfColMeta (41)`, `TfHashes (42)`, `TfCounts (43)` | Sorted `u64` hash + `u32` count arrays mapped directly via `Region<u64>`/`Region<u32>` (`SECTION_OPTIONAL`). Eliminates heap `FastMap` deserialization on open so `HeaderOnly` open stays `< 1 ms` even at 100M–1B rows |
| Hash Blocking | `BlockPassRanges (3)`, `BlockPostingKeys (4)`, `BlockFenceIndex (5)`, `BlockFenceRanges (6)`, `BlockPostingOff (7)`, `BlockPostingRecs (8)` | Sorted posting keys with a **4 KiB page-fence table** (`BLOCK_FENCE_STRIDE = 512`) bounding binary search to `<= 1` page read |
| SNM Blocking (optional) | `SnmPassRanges (32)`, `SnmKeyBlob (33)`, `SnmKeyOff (34)`, `SnmRecs (35)` | Lexicographically sorted SNM keys enabling true `±window` online probes |
| Keys & Normalized Hot Cols | `RecordKeyBlob (10)` .. `NormColOff (16)` | `O(log N)` external key lookup and pre-normalized columns for online scoring |
| Entity Map | `RecordToCluster (20)` .. `ClusterConfidence (23)` | Zero-copy `RecordId <-> ClusterId` mapping, `O(C log k)` heap `top_clusters`, and `group_by_cluster` deduplication |
| Cold Attributes & Metadata | `ColdAttrBlob (30)`, `ColdAttrOff (31)`, `MetadataJson (40, optional)` | Demand-paged raw attributes plus persisted cluster summary, blocking telemetry, `[u64; 10]` score histogram, and `veto_count` |

### Zero-Copy `Region<T>` & Page-Cache Warming (`region.rs`, `index.rs`)

- `Region<T>` supports owned `Vec<T>`, file-backed `Arc<Mmap>`, and `Arc<[u8]>` zero-copy shared buffers (`RmatchIndex::open_shared`).
- `RmatchIndex::warm()` prefaults all sections (`MADV_WILLNEED` + page touch).
- `RmatchIndex::warm_hybrid()` advises `MADV_RANDOM` on large demand-paged sections (`BlockPosting*`, `RecordKey*`, `NormCol*`, `ColdAttr*`, `Snm*`, `TfHashes`/`TfCounts`, `ClusterMembers`) while prefaulting only the compact hot metadata/fence tables (`BlockPassRanges`, `BlockFenceIndex`, `BlockFenceRanges`, `TfColMeta`) — keeping steady-state RSS compact while delivering sub-millisecond `p50` online queries.

---

## 7. Rich Streaming `RGRAPH01` Export (`rgraph_export.rs`)

`--emit-rgraph` (`write_rgraph01` / `write_rgraph01_external`) uses a **2-pass flat CSR** builder (zero `Vec<Vec<...>>`) and streaming `BufWriter<File>` output to emit CRC32C-verified `RGRAPH01` snapshots verified directly by `rgraph inspect --verify`:

- **Node labels & `NodeAttrs` (sections 15–20)**:
  - `GoldenEntity` (`label = 1`, key `<cluster_id>`, `NodeHotScores` = cluster confidence, plus `NodeAttrs` for `cluster_size`, `confidence`, and surviving GoldenEntity fields).
  - `SourceRecord` (`label = 2`, key `<source>:<record_key>`, `NodeAttrs` for `source` and `record_key`).
  - `Attribute` (`label = 3`, key `<column>:<normalized_value>`, `penalized = true` for hub-degree damping).
- **Edge types & `EdgeAttrs` (sections 21–27)**:
  - `RESOLVED_AS` (`SourceRecord -> GoldenEntity`, `confidence` edge attr).
  - `POSSIBLE_MATCH` (`SourceRecord <-> SourceRecord` for non-vetoed pairs with `p >= review_threshold`, `match_probability` and `match_weight` edge attrs).
  - `HAS_ATTR` (`SourceRecord -> Attribute`).
  - Optional `CANNOT_LINK` (`SourceRecord <-> SourceRecord`, enabled via `rgraph_emit_cannot_link = true`, `vetoed` + `match_weight` edge attrs).
- **`MetadataJson` (section 28), `NodeHotScores` (section 32), compressed `LabelIndex` (section 35), and `KeyRadixIndex` (section 38)**: native `RGRAPH01` sections storing snapshot provenance JSON, per-node confidence scores, compressed Roaring/bitpacked label bitmaps, and a 4 KiB page-fence index (`KEY_RADIX_STRIDE = 512`) bounding key lookup to `<= 1` NVMe page inside `rgraph` (all 30 sections verified by `rgraph inspect --verify`).

---

## 8. Production Service Runtime, CLI & Multi-Language Bindings

- **`rmatch-service` (`rmatchd` + `rmatch-mcp`)**: production parity with `rgraphd` — `rmatchd.toml` config, separated constant-time Bearer token auth (`--api-key`/`RMATCH_API_KEY` + `--admin-api-key`/`RMATCH_ADMIN_API_KEY`, optional `--public-metrics`), strict `--allowed-origin`/`Host` validation, `POST /v1/match` (`group_by_cluster`), `POST /v1/match/batch` (panic-resilient fixed-size worker pool), serialized `--snapshot-dir`-contained atomic hot-reload (`POST /admin/reload`, `409 Conflict` when busy), minimal `GET /healthz`/`GET /readyz`, `GET /metrics` (Prometheus counters + latency histogram), `GET /openapi.json` (OpenAPI 3.1), `--warm-hybrid` / `--warm`, and MCP `2025-03-26` (`POST /mcp` + stdio `rmatch-mcp`, 7 tools including `rmatch_match_batch` and `rmatch_list_clusters`).
- **`rmatch-cli`**: `train` (`--labels`, `--preset`), `dedupe` (`--external`, multi-file/glob `--input`, `--preset`, `--spill-dir`, `--threads`), `link`, `build-index` (`--external`), `eval` (`O(N)` Pairwise + B-cubed P/R/F1, multi-source aware), `match` (single `--record` + bounded BOM-aware JSONL `--input`/stdin batch + `--group-by-cluster`), `inspect`, `explain`, `report`, and `bench` (`--external` with streaming ground-truth F1).
- **`rmatch-py`**: PyO3 (`abi3-py39`) bindings with fluent `Model` / `ModelBuilder` DSL + 4 presets (`person_global`, `person_kz`, `company`, `product`), `Model.from_toml_str`, `rmatch.dedupe()` / `link()` returning zero-copy Arrow `clusters`, `pairs`, AND `golden` tables, `rmatch.train()` + `rmatch.explain()` with Jupyter `_repr_html_()` Waterfall/EM rendering, and `Index.match(..., group_by_cluster=True)`, `Index.match_batch()` (parallel GIL-released), `Index.top_clusters()`, `Index.explain_records()`, and `Index.warm_hybrid()`.
- **`rmatch-ffi` + `bindings/go`**: 24-symbol flat C-ABI (`cdylib` + `include/rmatch.h`) with `warm`/`warm_hybrid`, lossless IEEE-754 bits `match_grouped_bits`/`match_batch_bits`, `top_clusters`, `explain_records`, and self-contained Go SDK (`CGO_ENABLED=0` on Windows, `cgo` on Unix).
- **`rmatch-wasm`**: `wasm32-unknown-unknown` (`--no-default-features`) zero-trust browser deduplicator demo with domain presets, diagnostics, and full `WasmRmatchIndex` API.
