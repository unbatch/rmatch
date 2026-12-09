# Changelog

All notable changes to `rmatch` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-09

Initial open-source release of `rmatch`.

### Added
- **Core Entity Resolution Engine (`rmatch-core`)**:
  - Compact columnar storage (`RecordId(u32)`, `ClusterId(u32)`, `SourceId(u16)`, contiguous UTF-8 string blobs with `u64` offsets, parallel `NormalizedColumns::build` with 1-bit `valid_iin_bits`, reused across EM, blocking, scoring, and index serialization).
  - **13 built-in global + KZ/RU/UK/BE/Latin cross-script normalizers**: `kz_ru_lat` (combining-mark / Turkish `İ` folding, `Е/Ye`, `Ё/Yo`, `Ж/J`, Ukrainian/Belarusian Cyrillic `[єїґў]`), `phonetic`, `opf_strip` (Russian & Kazakh legal forms), `name_tokens`, `phone`, `date` (with `MM/DD/YYYY` fallback), `iin_bin` (official mod-11 two-pass Kazakhstan 12-digit IIN/BIN validation with birth-date and gender extraction), `email`, `id_alnum`, `alias_kz_ru_lat`, plus `lower`, `ascii`, and `none`.
  - **13 built-in comparators**: `exact`, `jaro`, `jaro_winkler`, `damerau_levenshtein` (stack zero-alloc `u16` DP + `TokenBuf`/`TrigramBuf`), `jaccard_tokens`, `cosine_trigram`, initial-aware `monge_elkan`, `alias_best_match`, `iin_bin`, `numeric_tolerance`, `relative_numeric_tolerance`, `date_tolerance_days`, and `geo_haversine_km`, plus cross-column `swap_column`, `alias_separator`, and IDF/stop-token aware blocking (`stop_tokens`).
  - **Compiled Fellegi-Sunter scoring & Semi-Supervised EM**: `CompiledScorer` (precomputed `base_bf` table + log2-odds pre-thresholding with TF-safe `suffix_max_weight`), unsupervised & semi-supervised Multi-Pass conditional EM (`EmConfig::labeled_pairs`, `TrainReport::{validation_f1, calibrated_threshold}`), singleton-pruned Term Frequency (TF) adjustment, `cannot-link` hard vetoes, built-in presets (`default_person_global`, `default_company`, `default_product`), `ModelSpec::diagnostics()`, and structured Waterfall JSON explainability.
  - **Bounded-RAM & Billion-Row External-Memory Pipeline (`--external`)**: multi-pass blocking (Equi-blocking, Sorted Neighborhood, MinHash LSH), `ExternalRecordStore` (`mmap` flat columnar temp files + `MADV_RANDOM`), radix-partitioned `ExternalTfDict`, O(1)-RAM `ExternalPriorPass` recomputation, true external k-way merge-sort for SNM (128-FD cap), adaptive 1024-partition 2-level bounded-FD spill with multi-threaded scoring and 8K-chunk `scored_pairs.bin`, file-backed Afforest WCC (`MmapMut`), $O(|V|+|E|)$ CSR Anti-Chaining Correlation Clustering with 2-way negative-cut bisection, and streaming Golden Record survivorship with per-field lineage.
  - **Zero-copy `RMATCH01` `mmap` binary index**: 64-byte-aligned single-file format with CRC32C checksums, atomic unique `.tmp` writes, 4 KiB page-fence `BlockingIndex` (`BLOCK_FENCE_STRIDE = 512`), true SNM sorted-key range sections, zero-copy POD `TfDict` optional sections (`TfColMeta = 41`, `TfHashes = 42`, `TfCounts = 43`) enabling `< 0.4 ms` `HeaderOnly` open at multi-million to billion-row scale, `StreamingRmatchWriter`, `Region::Shared` (`Arc<[u8]>`), branchless `Region<T>` + parallel `prefault()`, and `warm()` / `warm_hybrid()`.
  - **Rich streaming `RGRAPH01` export (`--emit-rgraph`)**: 2-pass flat CSR + streaming disk writer (`write_rgraph01`, `write_rgraph01_external`) with populated `NodeAttrs`, `EdgeAttrs` (`POSSIBLE_MATCH`, `RESOLVED_AS`), optional `CANNOT_LINK` edges, and `KeyRadixIndex` (section 38) verified by `rgraph inspect --verify`.
  - **Air-gapped HTML reporting & `O(N)` evaluation**: self-contained HTML reports with inline Waterfall charts and probability histograms, plus `O(N)` contingency-table Pairwise & B-cubed Precision/Recall/F1 evaluation.
- **Streaming I/O (`rmatch-io`)**:
  - Multi-file/glob streaming ingest (`expand_input_paths`, `peek_schema_columns`, `ingest_paths_to_external`) and chunked streaming export across Apache Parquet (ZSTD), Arrow `RecordBatch`, RFC-4180 CSV/TSV, and bounded-line BOM-aware JSONL.
- **CLI (`rmatch-cli`)**:
  - Standalone `rmatch` CLI with 10 commands (`train`, `dedupe`, `link`, `build-index`, `match`, `eval`, `inspect`, `explain`, `report`, `bench`) plus `-V`/`--version`.
- **Production Service & MCP (`rmatch-service`)**:
  - Read-only real-time HTTP/1.1 daemon (`rmatchd`) with `rmatchd.toml` config, separated constant-time Bearer auth (`--api-key`/`RMATCH_API_KEY` + `--admin-api-key`/`RMATCH_ADMIN_API_KEY`), `--snapshot-dir` containment and serialized `409 Conflict` atomic hot-reload (`POST /admin/reload`), bounded worker-pool `POST /v1/match/batch` with `group_by_cluster`, `GET /healthz`, `GET /readyz`, `GET /metrics` (Prometheus, opt-in `--public-metrics`), `GET /openapi.json` (OpenAPI 3.1), strict `--allowed-origin` / `Host` validation, hardened Explorer Web UI with CSP/security headers, and MCP `2025-03-26` (`POST /mcp` + stdio `rmatch-mcp` + 6 tools).
- **Language Bindings (`rmatch-py`, `rmatch-ffi`, `bindings/go`, `rmatch-wasm`)**:
  - **Python (`rmatch-py`)**: PyO3 (`abi3-py39`) fluent `Model` / `ModelBuilder` DSL + 4 presets, zero-copy Arrow C Data Interface (`__arrow_c_stream__`) for PyArrow/Polars/DuckDB, `rmatch.train()` / `explain()` with XSS-safe Jupyter `_repr_html_()`, parallel GIL-released `Index.match_batch()`, `Index.top_clusters()`, `Index.warm_hybrid()`, and PEP 561 `_rmatch.pyi` stubs.
  - **C-ABI & Go (`rmatch-ffi`, `bindings/go`)**: sound flat C-ABI (`cdylib` + `include/rmatch.h`) and self-contained Go SDK (`CGO_ENABLED=0` on Windows via `syscall.LazyDLL`, self-contained `cgo` on Unix).
  - **WebAssembly (`rmatch-wasm`)**: `wasm-bindgen` browser engine (`wasm32-unknown-unknown`) + zero-trust browser CSV deduplicator demo.
- **Security, Supply Chain, Fuzzing & Containerization**:
  - `deny.toml` (`cargo-deny` workspace + `rmatch-py`), 3 `cargo-fuzz` targets (`fuzz/`), multi-stage `Dockerfile` (`rust:1.100-slim-trixie` / `debian:trixie-slim` with `libjemalloc2` `LD_PRELOAD`), `SECURITY.md`, `CONTRIBUTING.md`, and complete `docs/` guide + 5-suite open-dataset benchmarks.
