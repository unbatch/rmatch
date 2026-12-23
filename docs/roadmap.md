# `rmatch` Roadmap

This roadmap tracks engineering milestones across accuracy, billion-row scale, production serving, and ecosystem ergonomics.

---

## Tier B — Billion-Row Scale & High-Impact Accuracy / Serving (Completed)

- [x] **Billion-row external-memory pipeline (`--external`)**: disk-backed `ExternalRecordStore` (`mmap` columnar temp files + `MADV_RANDOM`), multi-file/glob streaming Parquet/CSV/JSONL ingest, radix-partitioned `ExternalTfDict`, O(1)-RAM prior-pass recomputation (`ExternalPriorPass`), 8K-chunk streaming `scored_pairs.bin`, file-backed Afforest WCC (`MmapMut`), intra-WCC `cannot-link` filtering, 1-bit `multi_bits` membership, and chunked streaming cluster/golden/Parquet output.
- [x] **Streaming `RMATCH01` + Zero-Copy POD TF + `warm_hybrid`**: `StreamingRmatchWriter` (zero full-file `Vec<u8>`), optional zero-copy POD TF sections (`41`–`43`) keeping `< 1 ms` `HeaderOnly` open up to 1B rows, `Arc<[u8]>` zero-copy `open_shared`, and `warm()` / `warm_hybrid()`.
- [x] **True external k-way merge-sort for `SortedNeighborhood` (SNM) & 1024-partition parallel spill**: zero-clone index sort in memory, multi-level external k-way merge-sort (max 128 FDs), adaptive `SpillPartitions` up to `1024` partitions with 2-level bounded-FD fan-out, and multi-threaded spilled partition scoring.
- [x] **Hot-loop scoring & normalizer/comparator overhaul**: `CompiledScorer` (precomputed `base_bf` + log2-odds pre-thresholding skipping `powf`), 1-bit `valid_iin_bits`, stack scratch buffers in `similarity.rs`, `NormalizeMode::{Email, IdAlnum, AliasKzRuLat}`, `ComparatorKind::{MongeElkan, RelativeNumericTolerance, AliasBestMatch}`, cross-column `swap_column` (`first_name <-> surname`), `alias_separator`, IDF/stop-token aware blocking (`stop_tokens`), >5% skew recall warnings, `ModelSpec::diagnostics()`, and semi-supervised EM (`EmConfig::labeled_pairs` + CLI `--labels`).
- [x] **Rich streaming `RGRAPH01` export**: 2-pass flat CSR + streaming disk writer, populated `NodeAttrs` (`GoldenEntity` fields/size/confidence, `SourceRecord` source/key), populated `EdgeAttrs` (`POSSIBLE_MATCH` prob/weight, `RESOLVED_AS` confidence), optional `CANNOT_LINK` edges, and `KeyRadixIndex` (section 38) verified by `rgraph inspect --verify`.
- [x] **Production `rmatchd` parity with `rgraphd`**: `rmatchd.toml` config, separated constant-time Bearer token auth (`--api-key`/`RMATCH_API_KEY` + `--admin-api-key`/`RMATCH_ADMIN_API_KEY`, optional `--public-metrics`), strict `--allowed-origin` / `Host` checks, `POST /v1/match/batch` (bounded worker pool), `group_by_cluster` on `/v1/match`, serialized `--snapshot-dir`-contained atomic hot-reload (`POST /admin/reload`), `GET /readyz`, `GET /metrics` (Prometheus), `GET /openapi.json` (OpenAPI 3.1), and MCP `2025-03-26` + `rmatch_list_clusters`.
- [x] **CLI & Python Ergonomics**: `rmatch dedupe --external` (with multi-file/glob `--input`), `rmatch eval` (`O(N)` Pairwise + B-cubed P/R/F1), `rmatch match` (single + JSONL stdin batch), fluent Python `Model`/`ModelBuilder` DSL with 4 presets (`person_global`, `person_kz`, `company`, `product`), `rmatch.train()`, `res.golden` Arrow Table, `rmatch.explain()` with Jupyter `_repr_html_()`, `Index.match_batch()`, and `Index.top_clusters()`.

---

## Tier C — v0.2+ Platform & Ecosystem

### 1. Incremental / Delta Resolution & Persistent Entity IDs
- [x] **Stable entity ID assignment (`--previous-index old.rmatch`)** *(shipped in `v0.2.0`)*: preserve monotonic persistent `entity_id` stability across periodic batch refreshes (`RMATCH01` section `44` + `rmatch_core::delta`) while emitting explicit `NEW` / `UNCHANGED` / `MERGE` / `SPLIT` delta events (`--out-delta`) for downstream warehouses and `rgraph` snapshots.
- [x] **Externalized out-of-core anti-chaining partitioner** *(shipped in `v0.2.0`)*: bounded-FD 4-pass sharded anti-chaining partitioner in `external.rs` with bit-exact parity against unsharded clustering, keeping even 1B-row datasets with >50% duplicate density strictly under bounded private heap.

### 2. Extended Regional & Domain Normalizers
- [x] **Additional national identifier validators** *(shipped in `v0.2.0`)*: Russian INN/OGRN (`ru_inn`, `ru_ogrn`), Ukrainian EDRPOU/RNOKPP (`ua_edrpou`, `ua_rnokpp`), EU VAT/LEI (`eu_vat`, `lei`, ISO 17442 mod-97), IBAN (`iban`, ISO 13616 mod-97), and BIC/SWIFT (`bic`) codes with official check-digit verification and built-in `cannot-link` mismatch guards.
- [x] **CJK / Arabic / Greek transliteration plug-in modules** *(shipped in `v0.2.0`)*: zero-dependency `arabic_lat`, ISO 843 `greek_lat`, and `digits` normalizers, plus optional `--features transliterate` (`any_ascii`) powering `cjk_lat` / `unicode_translit` while keeping the core binary lean.

### 3. Packaging, Distribution & Interop
- [x] **Prebuilt wheels & release archives (`.github/workflows/release.yml`)** *(shipped in `v0.2.0`)*: automated `maturin` (`abi3-py39`) wheels, sdist, cross-platform CLI/service/FFI release archives (Linux `x86_64`/`arm64`, macOS `arm64`/`x86_64`, Windows `x86_64`), and verified `SHA256SUMS`.
- [ ] **Public registry publication (`crates.io` & PyPI)**: publish `rmatch-core`, `rmatch-io`, `rmatch-cli`, `rmatch-service`, `rmatch-ffi`, and `rmatch-wasm` to `crates.io` and `rmatch-py` wheels/sdist to PyPI via Trusted Publishing.
- [x] **DuckDB & Polars native plugin wrappers** *(shipped in `v0.2.0`, hardened in `v0.2.1`)*: `rmatch.polars` (`dedupe`, `link`, `match_df`, `df.rmatch` namespace) and `rmatch.duckdb` (`dedupe`, `link`, `match`, Arrow-vectorized + native fallback SQL UDFs `rmatch_normalize`, `rmatch_validate_id`, `rmatch_match_json`).
- [x] **Optional hybrid dense-vector reranking hook** *(shipped in `v0.2.0`)*: `vector::VectorColumn`, Arrow `FixedSizeList<Float32/Float64>` ingest, `ComparatorKind::CosineVector`, and optional `RMATCH01` sections `45`–`47` for sub-ms online cosine scoring without bundling heavy ML runtimes into `rmatch-core`.
