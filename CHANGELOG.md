# Changelog

All notable changes to `rmatch` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-30

### Added
- **Multi-index routing & R2/S3 `/admin/sync` in `rmatchd` (`rmatch-service`)**:
  - Added multi-index namespace `GET /v1/indexes` and `/v1/indexes/{name}/...` (`stats`, `match`, `match/batch`, `explain`, `entity/{id}`, `cluster/{id}`, `clusters`, `admin/reload`, `admin/sync`) with strict `{name}` validation (`^[a-z0-9][a-z0-9_-]{0,63}$`) and optional `index` parameter in MCP `tools/call`, while keeping all existing single-index `/v1/*` and `/admin/*` routes 100% backward-compatible.
  - Added verified R2/S3/HTTPS `manifest.json` sync puller (`GET`/`POST /admin/sync`, `GET`/`POST /v1/indexes/{name}/admin/sync`, plus optional periodic background watchers) enforcing HTTPS-only by default, DNS-pinned SSRF protection (`SsrfSafeDnsResolver` + literal-IP checks), `SSL_CERT_FILE` / `sync_ca_cert_file` custom CA bundles, pre-read & streaming download/gzip-bomb size caps, constant-time SHA-256 verification without digest-oracle leaks, full `RMATCH01` CRC32C verification BEFORE atomic rename/swap, RAII `TempFileGuard` cleanup, `409 Conflict` concurrency serialization, and `admin` scope/RBAC + CEF audit enforcement.
- **Privacy-Preserving Record Linkage (`rmatch_core::pprl`)**:
  - Added `#![forbid(unsafe_code)]` PPRL normalizer (`PprlKey` with versioned `key_id`, `ZeroizeOnDrop`, and redacted `Debug`; deterministic domain-separated HMAC-SHA256 `PprlHmacToken`; salted character q-gram `BloomFilter` with checked `(m_bits, k_hashes, q_gram_len)` bounds, `u128` Kirsch-Mitzenmacher double-hashing, UTF-8 char-boundary safety on KK/RU text, Dice/Jaccard similarity, composite CLK encoding, and `PprlNormalizer`).
- **Active-learning review export (`rmatch export-review` in `rmatch-cli`)**:
  - Added `rmatch export-review` exporting borderline `POSSIBLE_MATCH` pairs ranked by active-learning uncertainty (`uncertainty` / `desc` / `asc`) with full Fellegi-Sunter Waterfall breakdowns in JSONL or CSV (with CSV Formula Injection neutralization, anti-symlink checks, and RAII atomic writes) ready for Steward labeling and `rmatch train --labels`.
- **`v1.0.0` Compatibility & Contract Freeze (`docs/compatibility-v1.md`)**:
  - Published [v1.0 Compatibility & SemVer Freeze Policy](docs/compatibility-v1.md) and added automated freeze suites (`rmatch-core/tests/v1_contract_freeze.rs`, `rmatch-ffi/tests/abi_v1_freeze.rs`, `rmatch-service/tests/contract_v1_freeze.rs`) pinning `RMATCH01` wire format + all 33 section IDs, all 24 C-ABI v1 symbols, `/v1/` OpenAPI 3.1 endpoints, and all 7 MCP tools.

### Changed
- **Auth dependency sync (`rmatch-service --features enterprise-auth`)**: upgraded `unbatch-auth` compatibility to `v0.3.0`.
- **Hardening & Packaging**: enabled `#![forbid(unsafe_code)]` across `rmatch-service` and `rmatch-cli`, and bumped workspace, `rmatch-py`, `pyproject.toml`, and documentation to `1.0.0`.

## [0.2.2] - 2026-12-24

### Security
- Upgraded `unbatch-auth` to `v0.2.1` (`jsonwebtoken 10.4.0`, resolving `CVE-2026-25537` / `GHSA-h395-gr6q-cpjc`) in `rmatch-service --features enterprise-auth`.

### Fixed
- Hardened `rmatch-py` `_clean_scalar` against `O(2^d)` recursive JSON double-encoding, cyclic references, excessive nesting depth (`_MAX_NESTED_DEPTH = 32`), exponential shared-DAG node blowups (`_MAX_NESTED_NODES = 65_536`), and huge `Decimal` exponents; refreshed `README.md` and `docs/roadmap.md`.

## [0.2.1] - 2026-12-22

### Fixed
- **DuckDB UDF Hardening & Packaging (`rmatch-py`)**:
  - Hardened `rmatch.duckdb.register_udfs` with native scalar UDF fallback (full parity with Arrow UDFs across `rmatch_normalize`, `rmatch_validate_id`, and `rmatch_match_json`), narrow DuckDB error matching (never swallowing unrelated exceptions), and actionable `ImportError` when `numpy` is absent on DuckDB 2.0+; added `numpy>=1.24` to optional `[duckdb]`, `[all]`, and `[dev]` extras in `crates/rmatch-py/pyproject.toml` and CI `test-python`.

## [0.2.0] - 2026-12-22

### Added
- **Incremental / Delta Resolution & Persistent Entity IDs (`rmatch-core`, `rmatch-io`, `rmatch-cli`)**:
  - Added `rmatch_core::delta` (`reconcile_clusters`, `reconcile_clusters_with_table`, `reconcile_clusters_from_iter`, `write_delta_events_jsonl`) preserving monotonic persistent `entity_id`s across refreshes with deterministic 1-to-1 majority claiming and emitting structured `NEW`, `UNCHANGED`, `MERGE`, and `SPLIT` delta events.
  - Added optional backward-compatible `RMATCH01` section `44` (`ClusterPersistentIds`) + `IndexMetadata.next_entity_id`, zero-allocation `RmatchIndex::{resolve_source_key, record_cluster_info}`, persistent `GoldenEntity` keys in `write_rgraph01_with_entity_ids`, Parquet/JSONL `rmatch_io::write_delta_events`, and CLI `--previous-index` / `--out-delta` on `rmatch dedupe` and `rmatch build-index`.
- **Out-of-Core 4-Pass Sharded Anti-Chaining Partitioner (`rmatch-core`)**:
  - Added bounded-FD 4-pass sharded anti-chaining refinement in `external.rs` (auto-activating above memory budget or via `ExternalRunOptions::force_sharded_cluster`) with canonical adjacency/confidence ordering in `cluster.rs` guaranteeing bit-exact parity with unsharded clustering while keeping billion-row RAM bounded.
- **Regional/Financial ID Validators, Multi-Script Transliteration & Hybrid Dense Vector Scoring (`rmatch-core`, `rmatch-io`, `rmatch-py`)**:
  - Added `validators` module + 8 new `ComparatorKind` variants (`ru_inn`, `ru_ogrn`, `ua_edrpou`, `ua_rnokpp`, `eu_vat`, `lei`, `iban`, `bic`) with official check-digit verification (ISO 7064 Mod 97-10 `02..=98`, Spanish NIF/NIE/CIF, Dutch 11-proef & post-2020 Mod 97-10, etc.) and O(k) `cannot-link` conflict support.
  - Added zero-dependency `arabic_lat` & ISO 843 `greek_lat` (monotonic, polytonic & NFD-safe) normalizers, `digits`, plus opt-in `--features transliterate` (`any_ascii`) powering `cjk_lat` / `unicode_translit`.
  - Added `vector::VectorColumn` + `ComparatorKind::CosineVector`, native Arrow `FixedSizeList<Float32/Float64>` ingest in `rmatch-io`, and optional `RMATCH01` sections `45`–`47` (`VecColMeta`, `VecColValues`, `VecColValidBits`) for sub-ms online cosine scoring.
- **Enterprise Auth inside `rmatchd` (`rmatch-service`)**:
  - Added opt-in `--features enterprise-auth` (`unbatch-auth v0.2.0` with `local`, `oidc`, `ldap`, `api-tokens`, `cef`, `redb`, `axum`), declarative `[auth]` config in `rmatchd.toml`, fail-closed role/group/scope RBAC, CSRF-before-session enforcement, `must_change_password` lockout, CEF SIEM audit logging on `/admin/reload`, and 100% backward compatibility with static `--api-key` / `--admin-api-key`.
- **Polars & DuckDB Native Arrow Integrations & Release Pipeline (`rmatch-py`, `.github/workflows/release.yml`)**:
  - Added `rmatch.polars` (`dedupe`, `link`, `match_df`, thread-safe `df.rmatch` namespace) and `rmatch.duckdb` (`dedupe`, `link`, `match`, Arrow-vectorized SQL UDFs `rmatch_normalize`, `rmatch_validate_id`, `rmatch_match_json`) plus native `Index.match_arrow_stream` and `validate_id`.
  - Added `.github/workflows/release.yml` and `scripts/release_meta.py` building release archives, `abi3-py39` wheels, sdist, and verified `SHA256SUMS` (with `# TODO` registry-publish stubs).

## [0.1.1] - 2026-12-13

### Added
- **Rich `RGRAPH01` metadata & indexes (`rmatch-core`)**:
  - Native `MetadataJson` (section 28), `NodeHotScores` (section 32), and compressed Roaring/bitpacked `LabelIndex` (section 35) verified directly by `rgraph inspect --verify`, plus the [Graph Export & `rgraph`](docs/graph-export-and-rgraph.md) guide.
- **FFI, Go, WASM, Python & MCP parity (`rmatch-ffi`, `bindings/go`, `rmatch-wasm`, `rmatch-py`, `rmatch-service`)**:
  - Added Tier B parity across C-ABI / Go / WASM (`warm`, `warm_hybrid`, `match_grouped`, lossless IEEE-754 `match_grouped_bits`/`match_batch_bits`, `top_clusters`, `explain_records`, domain presets, and `top_k == 0` support), `rmatch_match_batch` MCP tool (7 tools total), `rmatch-mcp` `--warm-hybrid`/`--warm`/`--no-warm`, and `Model.from_toml_str` / `Index.explain_records` in Python.
- **Safe spill-column access & executable doctests (`rmatch-core`)**:
  - Added `DiskStringColumn::try_get()` returning `io::Result<&str>`, `# Panics` documentation on `StringColumn::get()`, and runnable rustdoc examples across `rmatch-core` using `?` error propagation.

### Fixed & Hardened
- **Soundness, FFI & Strict Lint Hardening (`rmatch-core`, `rmatch-ffi`, `rmatch-service`, workspace)**:
  - Fixed `Region<T>` soundness and checked binary bounds across `RMATCH01` / `RGRAPH01` / `TfTable`, added Miri CI coverage, and replaced `unsafe { std::str::from_utf8_unchecked(...) }` over mmap'd spill files in `DiskStringColumn::get()` with checked `std::str::from_utf8` and offset validation (eliminating UB on corrupted spill files).
  - Added `handle.is_aligned()` validation alongside `handle.is_null()` across all `rmatch-ffi` C-ABI exports with unit-test coverage.
  - Replaced narrowing `elapsed.as_micros() as u64` in `rmatch-service` with saturating `u64::try_from(...).unwrap_or(u64::MAX)`, and widened `civil_iso_from_days` in `rmatch-io` to overflow-safe `i64`.
  - Elevated workspace and `rmatch-py` Clippy lints (`correctness`, `suspicious`, `unwrap_used`, `expect_used`, `panic`, `undocumented_unsafe_blocks`, `allow_attributes` set to `deny`) and replaced global `cast_possible_truncation` / `cast_precision_loss` / `missing_errors_doc` allows with `# Errors` docs and narrow reasoned `#[expect(...)]` annotations.
- **Engine & Format Parity (`rmatch-core`)**:
  - `INCOMPAT_FLAG_POD_TF` header bit gating zero-copy POD TF sections (`41`–`43`) so legacy readers fail closed; `wasm32`-safe checked header/section offset arithmetic; Windows atomic-rename & temp-handle drop-order fixes; `StreamingRmatchWriter` `Drop` cleanup on error.
  - Sparse `O(k + |E|)` refinement for >256-node components (`anti_chaining`), `O(k)` `ConflictKeyGroups` for transitive `cannot-link`, single-pass external MinHash LSH hash table on disk, stratified weighted `LinkOnly` u-sampling, deterministic 80/20 holdout for semi-supervised EM, single-pass zero-alloc `monge_elkan` & `alias_best_match`, and exact Golden Record tie-breaker parity between in-memory and `--external`.
- **IO, Service & CLI (`rmatch-io`, `rmatch-service`, `rmatch-cli`)**:
  - Arrow `Decimal128`/`Decimal256`/`List`/`LargeList`/`FixedSizeList` ingest, multi-segment directory globs (`data/*/part_*.parquet`), golden column collision disambiguation (`attr_*`), and JSONL `rec_id`/case-insensitive key parity.
  - RFC 9110 case-insensitive `Bearer` auth, OpenAPI 3.1 path/query parameters, Explorer UI Bearer token input & `group_by_cluster` toggle, and strict MCP argument validation.
  - Strict CLI flag parsing (`--flag=value`, flag-value isolation), `--preset` across commands, multi-source `rmatch eval`, and exact streaming ground-truth F1 in `rmatch bench --external`.
- **Benchmarks & Docs**:
  - Fixed Splink 5.0 SQL transliteration & skew-guard methodology, refreshed `10M --external` and 5-suite open-dataset results, and synced crate READMEs and documentation.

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
