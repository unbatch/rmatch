<p align="center"><img src="docs/assets/banner.png" alt="rmatch"></p>

<p align="center">
  <a href="https://github.com/unbatch/rmatch/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/unbatch/rmatch/ci.yml?branch=main&label=ci&style=flat-square&labelColor=101418" alt="CI"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v0.1.0-ff5a1f?style=flat-square&labelColor=101418" alt="Release v0.1.0"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/rust-1.100%2B-ff5a1f?style=flat-square&labelColor=101418" alt="Rust 1.100+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-ff5a1f?style=flat-square&labelColor=101418" alt="Apache-2.0"></a>
</p>

`rmatch` is a single-binary Rust Entity Resolution & Record Linkage engine (Fellegi-Sunter + Multi-Pass Semi-Supervised EM + Term Frequency adjustment + Anti-Chaining Correlation Clustering) built for **billion-row external-memory batch deduplication** (`RecordId(u32)` ceiling `4.29B` rows on bounded RAM), sub-millisecond read-only real-time matching (`RMATCH01` zero-copy `mmap` index with POD TF dictionaries), and rich streaming graph export to [`unbatch/rgraph`](https://github.com/unbatch/rgraph) (`RGRAPH01`).

## Key Capabilities

- **Billion-row external-memory pipeline (`--external`)**: disk-backed `ExternalRecordStore` (`mmap` columnar temp files + multi-file/glob Parquet/CSV/JSONL streaming ingest), radix-partitioned `ExternalTfDict`, O(1)-RAM prior-pass recomputation, true external k-way merge-sort for `SortedNeighborhood` (SNM), adaptive 1024-partition bounded-FD spill with multi-threaded scoring and 8K-chunk disk-backed `scored_pairs.bin`, file-backed Afforest WCC (`MmapMut`), streaming Golden Records, and `StreamingRmatchWriter` (zero full-file RAM buffer).
- **Global + KZ/RU/Latin cross-script normalization & rich comparators**: 13 built-in normalizers (Cyrillic ↔ Qazaq Latin 2021 ↔ ICAO/SWIFT/GOST folding, `phonetic`, `name_tokens`, `opf_strip`, official mod-11 Kazakhstan **IIN/BIN validator**, `email`, `id_alnum`, `alias_kz_ru_lat`) and 13 comparators (`exact`, `jaro`, `jaro_winkler`, `damerau_levenshtein`, `jaccard_tokens`, `cosine_trigram`, initial-aware `monge_elkan`, `alias_best_match`, `iin_bin`, `numeric_tolerance`, `relative_numeric_tolerance`, `date_tolerance_days`, `geo_haversine_km`), plus cross-column `swap_column` and IDF/stop-token blocking (`stop_tokens`).
- **Compiled Fellegi-Sunter scoring & Semi-Supervised EM**: `CompiledScorer` (precomputed `base_bf` table + log2-odds pre-thresholding skipping `powf`), unsupervised & semi-supervised Multi-Pass EM (`--labels pairs.csv` with validation F1 + threshold calibration), `ModelSpec::diagnostics()`, Term Frequency (TF) adjustment, `cannot-link` hard vetoes, and structured **Waterfall JSON** explainability.
- **Zero-copy `RMATCH01` `mmap` index with POD TF & `warm_hybrid`**: single-file 64-byte-aligned format with CRC32C checksums, 4 KiB page-fence blocking (`BLOCK_FENCE_STRIDE = 512`), zero-copy POD `TfDict` sections (`41`–`43` — **`< 0.4 ms` `HeaderOnly` open** on multi-GB indexes with zero heap `FastMap` deserialization), `Arc<[u8]>` `open_shared`, and `warm()` / `warm_hybrid()`.
- **Rich streaming `--emit-rgraph` (`RGRAPH01`) export**: 2-pass flat CSR + streaming disk writer emitting `GoldenEntity` / `SourceRecord` / penalized `Attribute` nodes with populated `NodeAttrs`, `EdgeAttrs` (`POSSIBLE_MATCH` prob/weight, `RESOLVED_AS` confidence), optional `CANNOT_LINK` edges, and `KeyRadixIndex` (section 38) verified by `rgraph inspect --verify`.
- **Production `rmatchd`, CLI, Python DSL, C/Go, & WebAssembly**:
  - `rmatchd`: `rmatchd.toml` config, separated constant-time Bearer auth (`--api-key`/`RMATCH_API_KEY` + `--admin-api-key`/`RMATCH_ADMIN_API_KEY`, optional `--public-metrics`), strict `--allowed-origin` / `Host` enforcement, `POST /v1/match` (`group_by_cluster`), `POST /v1/match/batch` (bounded worker pool), serialized `--snapshot-dir`-contained atomic hot-reload (`POST /admin/reload`), `GET /healthz`, `GET /readyz`, `GET /metrics` (Prometheus), `GET /openapi.json` (OpenAPI 3.1), hardened Explorer UI, and MCP `2025-03-26` (`POST /mcp` + stdio `rmatch-mcp`, 7 tools including `rmatch_match_batch`).
  - `rmatch` CLI (10 commands): `train`, `dedupe`, `link`, `build-index`, `match`, `eval`, `inspect`, `explain`, `report`, `bench`.
  - `rmatch-py`: fluent `Model` / `ModelBuilder` DSL (`Model.person_global()`, `person_kz()`, `company()`, `product()`), zero-copy Arrow C Stream `clusters`, `pairs`, and `golden` tables, `rmatch.train()` + `rmatch.explain()` with Jupyter `_repr_html_()`, `Index.match_batch()`, `Index.top_clusters()`, and `Index.warm_hybrid()`.
  - `rmatch-ffi` + `bindings/go` + `rmatch-wasm` (zero-trust browser CSV deduplicator).

---

## Quickstart

Requires Rust `1.100+`.

```bash
# 1. Build the CLI and HTTP/MCP service
cargo build --locked --release -p rmatch-cli -p rmatch-service

# 2. Deduplicate dirty KZ/RU/Latin records (or multi-file glob shards with --external)
./target/release/rmatch dedupe \
  --input examples/entities_crm.csv \
  --model examples/model_kz_entities.toml \
  --out-clusters out/clusters.csv \
  --out-golden out/golden.parquet \
  --out-index out/entities.rmatch \
  --emit-rgraph out/entities.rgraph \
  --report out/report.html \
  --train-em

# 3. Verify both binary formats with CRC32C
./target/release/rmatch inspect out/entities.rmatch --verify
rgraph inspect out/entities.rgraph --verify

# 4. Run real-time CLI matching
./target/release/rmatch match --index out/entities.rmatch --group-by-cluster \
  --record '{"name":"Nurlan Akhmetov","dob":"1990-05-14","phone":"87015551234"}'

# 5. Serve production matching API, Prometheus metrics, Explorer UI, and MCP 2025-03-26
./target/release/rmatchd --index out/entities.rmatch --bind 127.0.0.1:8090 --warm-hybrid
# Open http://127.0.0.1:8090/, GET /metrics, GET /openapi.json, or POST /v1/match/batch
```

For multi-file `--external` workflows, `model.toml` authoring, `rmatchd.toml` auth/hot-reload, and `rmatch-mcp` setup, see [Getting Started](docs/getting-started.md) and [Model & CLI Reference](docs/model-and-cli-reference.md).

---

## Embedded Python & Rust API

### Python (Zero-Copy Arrow for PyArrow, Polars, DuckDB, Pandas)

```python
import duckdb, rmatch

rel = duckdb.sql("SELECT * FROM read_csv('examples/entities_crm.csv')")
trained = rmatch.train(rel, model=rmatch.Model.person_kz())
res = rmatch.dedupe(rel, model=trained.model, out_index_path="out/entities.rmatch")

with rmatch.Index.open("out/entities.rmatch", verify_mode="header_only") as idx:
    idx.warm_hybrid()
    hits = idx.match({"name": "Nurlan Akhmetov", "phone": "87015551234"}, group_by_cluster=True)
```

### Rust (`rmatch-core`)

```rust
use std::collections::HashMap;
use rmatch_core::index::{RmatchIndex, VerifyMode};

let idx = RmatchIndex::open("out/entities.rmatch", VerifyMode::HeaderOnly)?;
idx.warm_hybrid();

let query = HashMap::from([
    ("name".into(), "Nurlan Akhmetov".into()),
    ("phone".into(), "87015551234".into()),
]);
let resp = idx.match_record_grouped(&query, 5, 0.50, true);
```

See [Language Bindings](docs/language-bindings.md) for complete Rust, Python, C-ABI, Go, and WebAssembly examples.

---

## Measured Benchmarks

All measurements run on a single host (`Intel x86_64`, 32 logical cores, 256 GiB RAM, `--release` with `lto = true`, `codegen-units = 1`) against **`Splink 5.0.0` on `DuckDB 2.0.1`**. Full methodology, all 5 suites, and 1B-row projections live in [`docs/benchmarks.md`](docs/benchmarks.md) and [`benchmarks/eval_open_datasets.py`](benchmarks/eval_open_datasets.py).

### 2M, 5M & 10M Scale (`rmatch --external` vs `Splink 5.0` with SQL Translit + Skew Guards)

| Dataset / Scale | Engine | Time | Peak Private / Total RSS | Cluster F1 | `RMATCH01` Open / Match p50 |
|---|---|---:|---:|---:|---|
| `MusicBrainz 2M` (1.94M) | `rmatch` (in-memory) | **9.02 s** | 977 / 796 MiB | **0.3303** | `625 MiB`: **0.274 ms** / **182 µs** |
| `MusicBrainz 2M` (1.94M) | **`rmatch --external` (128 MiB)** | 24.62 s | **189** / **413 MiB** | 0.3124 | — |
| `MusicBrainz 2M` (1.94M) | `Splink 5.0` *(SQL skew guard)* | 29.51 s | 8,507 / 6,977 MiB | 0.0000 *(154B FP)* | — |
| `synth_2m` (2M Cyr/Lat) | **`rmatch --external` (256 MiB)** | **5.67 s** | **210** / **397 MiB** | **0.9752** | `557 MiB`: **0.265 ms** / **87 µs** |
| `synth_2m` (2M Cyr/Lat) | `Splink 5.0` *(+ SQL translit)* | 5.73 s | 3,117 / 2,093 MiB | 0.4343 | — |
| `synth_5m` (5M Cyr/Lat) | **`rmatch --external` (512 MiB)** | **17.72 s** | **553** / **973 MiB** | **0.9355** | `1.35 GiB`: **0.239 ms** / **115 µs** |
| `synth_5m` (5M Cyr/Lat) | `Splink 5.0` *(+ SQL translit)* | 20.72 s | 7,725 / 6,412 MiB | 0.2315 | — |
| `bench_10m` (10M KZ/RU/Lat) | **`rmatch bench --external` (1 GiB)** | 150.93 s *(resolve)* | **1.15** / **2.51 GiB** | **0.9746** | `3.13 GiB`: **0.374 ms** / **173 µs** |

### Open Datasets: `rmatch` vs `Splink 5.0`

| Public Dataset | Scale | `rmatch` Time / RSS | `Splink 5.0` Time / RSS | `rmatch` Quality | `Splink 5.0` Quality |
|---|---|---:|---:|---|---|
| `historical_50k` (MIT) | 50,578 rows (5,156 clusters) | **0.28 s / 38.9 MiB** | 1.84 s / 392.4 MiB | F1 **0.8283** (anti-chain P=**0.9899**) | F1 0.8285 (P=0.9161) |
| `febrl4` (MIT) | 5,000 × 5,000 link | **0.19 s / 13.7 MiB** | 1.49 s / 239.4 MiB | F1 **0.9989** / PR-AUC **0.9986** | F1 0.9977 / PR-AUC 0.9966 |
| `DBLP-Scholar` (CC-BY-4.0) | 2,616 × 64,263 link | **0.74 s / 48.6 MiB** | 2.02 s / 438.8 MiB | F1 **0.8506** / PR-AUC **0.8377** | F1 0.7350 / PR-AUC 0.6803 |
| `OpenSanctions` Slice 3A (Cyrillic↔Latin) | 42,638 entities (25,998 pairs) | 28.50 s / **93.3 MiB** | 4.62 s / 1,784 MiB (raw)<br>**2.12 s** / 1,031 MiB (+translit) | F1 **0.6131** / PR-AUC **0.4643** (out-of-box) | F1 0.0203 (raw)<br>F1 0.4156 (+Py translit) |
| `MusicBrainz 200K` (CC-BY-4.0) | 193,750 rows (100k clusters) | **0.83 s / 86.1 MiB** | 3.35 s / 615.3 MiB | F1 **0.5159** (P=**0.7574**); `rmatchd` **11,052 QPS** | F1 0.1411 (P=0.0801 WCC snowball) |

---

## Workspace & Bindings

| Package | Role | Key Dependencies |
|---|---|---|
| [`crates/rmatch-core`](crates/rmatch-core/README.md) | Columnar + external-memory engine, normalizers, `CompiledScorer`, 1024-partition spill & external SNM, semi-supervised EM, Afforest WCC + Anti-Chaining, streaming `RMATCH01` (POD TF + `warm_hybrid`), rich streaming `RGRAPH01` | Optional `memmap2` (`wasm32`-ready with `--no-default-features`), `serde`, `serde_json`, `toml` |
| [`crates/rmatch-io`](crates/rmatch-io/README.md) | Multi-file/glob streaming Parquet, Arrow `RecordBatch`, CSV, TSV, and JSONL ingest & external chunked export | `rmatch-core`, `parquet`, `arrow-array`, `arrow-schema` |
| [`crates/rmatch-cli`](crates/rmatch-cli/README.md) | Standalone `rmatch` CLI (`train`, `dedupe`, `link`, `build-index`, `match`, `eval`, `inspect`, `explain`, `report`, `bench`) | `rmatch-core`, `rmatch-io` |
| [`crates/rmatch-service`](crates/rmatch-service/README.md) | Production `rmatchd` (`rmatchd.toml`, separated `--api-key`/`--admin-api-key` auth, `--snapshot-dir`, `--public-metrics`, `--allowed-origin`, `/v1/match/batch`, `/admin/reload`, `/readyz`, `/metrics`, `/openapi.json`), Explorer UI, MCP `2025-03-26` | `rmatch-core`, `axum`, `tokio`, `serde`, `serde_json`, `toml` |
| [`crates/rmatch-ffi`](crates/rmatch-ffi/README.md) | Flat C-ABI (`cdylib` + [`include/rmatch.h`](crates/rmatch-ffi/include/rmatch.h)) | `rmatch-core`, `serde_json` |
| [`crates/rmatch-wasm`](crates/rmatch-wasm/README.md) | `wasm-bindgen` browser engine (`wasm32-unknown-unknown`) + zero-trust browser CSV deduplicator demo | `rmatch-core` (`default-features = false`), `wasm-bindgen` |
| [`crates/rmatch-py`](crates/rmatch-py/README.md) | PyO3 (`abi3-py39`) Python bindings with fluent `ModelBuilder` DSL, presets, `train`/`explain` HTML, zero-copy Arrow (`clusters`/`pairs`/`golden`), `match_batch`, `warm_hybrid` | `rmatch-core`, `rmatch-io`, `arrow-array` (`ffi`), `pyo3` |
| [`bindings/go`](bindings/go/README.md) | Go SDK (`CGO_ENABLED=0` on Windows via `syscall.LazyDLL`, `cgo` on Linux/macOS) | Go stdlib |
| [`examples/`](examples/README.md) & [`benchmarks/`](benchmarks/README.md) | KZ/RU/Lat entity & watchlist CSVs, `model.toml`, `rmatch -> rgraph` pipeline, reproducible F1/latency benchmarks | Python (`duckdb`, `splink`) for comparison scripts |

---

## Non-Goals

`rmatch` does not target:
- Online mutable multi-writer OLTP entity databases. Pair immutable `RMATCH01` snapshots with `--external` batch rebuilds and zero-downtime `POST /admin/reload` swaps (and stream `--emit-rgraph` into `rgraph` for interactive graph traversal).
- Distributed multi-host Spark/Ray clusters (single-host `--external` scales up to `4.29B` rows on 16–64 GiB NVMe hosts).
- Opaque black-box scorers without per-field explainability.

---

## Documentation

- **Documentation Guide**: [Docs Home](docs/index.md) · [Why rmatch & Non-Goals](docs/why-rmatch.md) · [Getting Started](docs/getting-started.md) · [Model & CLI Reference](docs/model-and-cli-reference.md) · [Architecture](docs/architecture.md) · [RMATCH01 Binary Format](docs/rmatch01-binary-format.md) · [HTTP Service & MCP](docs/service.md) · [Language Bindings](docs/language-bindings.md) · [Graph Export & rgraph](docs/graph-export-and-rgraph.md) · [Benchmarks & Scaling](docs/benchmarks.md) · [Security & Operations](docs/security-and-operations.md) · [Roadmap](docs/roadmap.md)
- **Project**: [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md)

## License

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).
