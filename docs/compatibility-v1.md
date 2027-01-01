# v1.0 Compatibility & SemVer Freeze Policy

**Status:** Frozen as of **`v1.0.0`** (2026-12-30).

This document defines the stability and Semantic Versioning (SemVer 2.0.0) freeze contract for `rmatch` `v1.x` across the binary index format (`RMATCH01`), Rust core crate (`rmatch-core`), C-ABI shared library (`rmatch-ffi`), HTTP/MCP service (`rmatchd` / `rmatch-mcp`), CLI (`rmatch`), Python bindings (`rmatch-py`), Go bindings (`bindings/go`), and WebAssembly bindings (`rmatch-wasm`).

## Versioning Policy

- **Patch releases (`1.x.Y`)**: bug fixes, security hardening, performance improvements, and internal optimizations only. No breaking API, ABI, wire-format, or MSRV changes.
- **Minor releases (`1.X.0`)**: strictly additive capabilities (new optional `RMATCH01` sections with `SECTION_OPTIONAL`, new compatible header flags, new HTTP/MCP optional fields or endpoints, new additive FFI symbols, new CLI flags/subcommands, or new public Rust APIs). Existing `1.0` indexes, callers, and clients continue to work without modification.
- **Major releases (`2.0.0`)**: required for any breaking change to frozen binary layouts, required Rust signatures, C-ABI symbol signatures, or `/v1/` HTTP/MCP response contracts.

---

## 1. `RMATCH01` Binary Index Format

Indexes written by any `v1.x` release remain readable by all later `v1.y` (`y >= x`) releases, and indexes using only `v1.0` required sections and `SECTION_OPTIONAL` extensions remain readable by `v1.0` readers.

| Invariant | Frozen v1.0 Contract |
|---|---|
| File magic | `b"RMATCH01"` at bytes `[0..8]` |
| Format version | `1u32` (little-endian) at bytes `[8..12]` |
| Fixed header prefix | `40` bytes (`magic`, `format_version`, `flags`, `record_count`, `cluster_count`, `created_at`, `section_count`, `dataset_len`), followed by UTF-8 `dataset` padded to 8-byte boundary |
| Section directory | `section_count` entries × `40` bytes (`kind: u32`, `elem_size: u32`, `offset: u64`, `elem_len: u64`, `checksum: u64`, `flags: u64`), capped at `128` entries |
| Header integrity checksum | Trailing `8`-byte little-endian `CRC32C` over `[0..dir_end]`, verified unconditionally on every open (`VerifyMode::{Full, Structural, HeaderOnly}`) |
| Payload alignment | Every section starts at a `64`-byte aligned file offset |
| Checksum algorithm | `CRC32C` (Castagnoli, `COMPAT_FLAG_CHECKSUM_CRC32C = 1 << 17`) |
| Page-fence stride | `BLOCK_FENCE_STRIDE = 512` (`512 × 8 B = 4 KiB` page-fence entries in `BlockFenceIndex`) |
| Flag masks | Low 16 bits (`0x0000_FFFF`) = incompatible flags (unknown bits rejected; bit `0` = `INCOMPAT_FLAG_POD_TF`); high 16 bits (`0xFFFF_0000`) = compatible flags (unknown bits safely ignored; bit `17` = `COMPAT_FLAG_CHECKSUM_CRC32C`) |
| Section IDs | All 33 assigned `SectionKind` discriminants (`1..=8`, `10..=16`, `20..=23`, `30..=35`, `40..=47`) are permanently assigned and never reused for different layouts; `SECTION_OPTIONAL = 1 << 0` marks skippable optional sections (`32..=35`, `40..=47`) |

Automated enforcement: [`crates/rmatch-core/tests/v1_contract_freeze.rs`](https://github.com/unbatch/rmatch/blob/main/crates/rmatch-core/tests/v1_contract_freeze.rs).

---

## 2. `rmatch-core` Rust Crate API

- **`wasm32` portability**: `rmatch-core` with `--no-default-features` MUST continue to compile cleanly on `wasm32-unknown-unknown` (no filesystem or `mmap` dependencies).
- **Frozen core surfaces**: `RecordTable`, `RecordId`, `ClusterId`, `SourceId`, `ModelSpec`, `BlockingRule`, `ComparisonRule`, `ComparisonLevel`, `NormalizeMode`, `ComparatorKind`, `NormalizedColumns`, `TfTable`, `CompiledScorer`, `MatchDecision`, `MatchExplanation`, `WaterfallStep`, `ClusterResult`, `GoldenRecord`, `RmatchIndex`, `VerifyMode`, `MatchHit`, `MatchResponse`, `delta` (`reconcile_clusters*`, `DeltaEvent`), `pprl` (`PprlKey`, `PprlHmacToken`, `BloomConfig`, `BloomFilter`, `PprlNormalizer`, `pprl_hmac_token`), `validators`, `vector::VectorColumn`, and `rgraph_export`.
- **PPRL wire tokens**: `pprl1:<key_id>:<64-hex>` (domain-separated HMAC-SHA256) and `pprlbf1:<key_id>:<m_bits>:<k_hashes>:<q_gram_len>:<hex_bytes>` (salted character q-gram Bloom filter) remain stable across `v1.x`.
- **MSRV**: Rust `1.100` (edition 2024). MSRV increases happen only in minor releases and are documented in `CHANGELOG.md`.

---

## 3. `rmatch-ffi` C-ABI v1 (24 Frozen Symbols)

`rmatch-ffi` exposes a flat, callback-free C-ABI declared in [`crates/rmatch-ffi/include/rmatch.h`](https://github.com/unbatch/rmatch/blob/main/crates/rmatch-ffi/include/rmatch.h) with `RMATCH_ABI_VERSION == 1` (`rmatch_abi_version() == 1`).

- **Memory & error contract**:
  - Every non-NULL `char *` returned by `rmatch_*` is Rust-allocated UTF-8 text/JSON and MUST be freed via `rmatch_free_string()`.
  - `rmatch_last_error()` returns a borrowed thread-local `const char *` valid until the next `rmatch_*` call on the same OS thread; callers MUST NOT free it.
  - `RMATCH_VERIFY_*` constants (`0 = Structural`, `1 = Full`, `2 = HeaderOnly`) are frozen.
- **Frozen 24 symbols**:
  - **ABI & errors (3)**: `rmatch_abi_version`, `rmatch_last_error`, `rmatch_free_string`.
  - **Index lifecycle (3)**: `rmatch_index_open`, `rmatch_index_open_bytes`, `rmatch_index_close`.
  - **Metadata & warmup (5)**: `rmatch_index_record_count`, `rmatch_index_cluster_count`, `rmatch_index_stats_json`, `rmatch_index_warm`, `rmatch_index_warm_hybrid`.
  - **Matching, explainability & inspection (11)**: `rmatch_index_match_json`, `rmatch_index_match_ppm_json`, `rmatch_index_match_grouped_json`, `rmatch_index_match_grouped_bits_json`, `rmatch_index_match_batch_json`, `rmatch_index_match_batch_bits_json`, `rmatch_index_top_clusters_json`, `rmatch_index_explain_ids_json`, `rmatch_index_explain_records_json`, `rmatch_index_get_entity_json`, `rmatch_index_get_cluster_json`.
  - **Standalone normalization & validation (2)**: `rmatch_normalize_text`, `rmatch_validate_iin_bin`.
- **Evolution rule**: Existing symbol names, parameter lists, and return types never change in `v1.x`. New features are exposed via additive symbols or optional JSON keys.

Automated enforcement: [`crates/rmatch-ffi/tests/abi_v1_freeze.rs`](https://github.com/unbatch/rmatch/blob/main/crates/rmatch-ffi/tests/abi_v1_freeze.rs).

---

## 4. `rmatchd` `/v1/` HTTP & MCP Contracts

- **HTTP routes**:
  - **Single-index default routes (100% backward-compatible)**: `GET /v1/stats`, `POST /v1/match`, `POST /v1/match/batch`, `POST /v1/explain`, `GET /v1/entity/{id}`, `GET /v1/cluster/{id}`, `GET /v1/clusters`, `POST /admin/reload`, `{GET,POST} /admin/sync`.
  - **Multi-index namespace**: `GET /v1/indexes` and `/v1/indexes/{name}/...` (`stats`, `match`, `match/batch`, `explain`, `entity/{id}`, `cluster/{id}`, `clusters`, `admin/reload`, `admin/sync`), with strict `{name}` validation (`^[a-z0-9][a-z0-9_-]{0,63}$`).
  - **Operations & UI**: `GET /`, `GET /healthz`, `GET /readyz`, `GET /metrics`, `GET /openapi.json`, `POST /mcp`.
  - **Additive JSON policy**: clients SHOULD ignore unknown fields in JSON responses; `v1.x` releases never remove or change the type of existing response fields or documented status codes (`400`, `401`, `403`, `404`, `409`, `413`, `500`, `503`).
- **MCP JSON-RPC 2.0 (`POST /mcp` and `rmatch-mcp` stdio)**:
  - Protocol `2025-03-26` supporting `initialize`, `notifications/initialized`, `ping`, `tools/list`, and `tools/call`.
  - Frozen 7 tool names: `rmatch_match`, `rmatch_match_batch`, `rmatch_explain`, `rmatch_get_entity`, `rmatch_get_cluster`, `rmatch_list_clusters`, `rmatch_stats`.
  - Existing tool argument names and response payloads remain backward-compatible across `v1.x` (optional `index` argument selects a named index on multi-index `rmatchd` instances).

Automated enforcement: [`crates/rmatch-service/tests/contract_v1_freeze.rs`](https://github.com/unbatch/rmatch/blob/main/crates/rmatch-service/tests/contract_v1_freeze.rs).

---

## 5. CLI & Language Bindings (`rmatch`, `rmatch-py`, `bindings/go`, `rmatch-wasm`)

- **`rmatch` CLI (11 commands)**: `train`, `dedupe`, `link`, `build-index`, `match`, `eval`, `inspect`, `explain`, `report`, `export-review`, `bench`. Existing flag names, `--preset` names, and JSON output fields remain backward-compatible across `v1.x`.
- **`rmatch-py` (`abi3-py39`, PEP 561 typed)**: `Model`, `ModelBuilder`, `Index`, `Explanation`, `train`, `dedupe`, `link`, `explain`, `normalize_text`, `validate_id`, `validate_iin_bin`, and optional `rmatch.polars` / `rmatch.duckdb` namespaces remain backward-compatible across `v1.x`.
- **`bindings/go` & `rmatch-wasm`**: Go SDK over the 24-symbol C-ABI and `wasm-bindgen` browser engine remain backward-compatible across `v1.x`.
