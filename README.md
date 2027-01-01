<p align="center"><img src="docs/assets/banner.png" alt="rmatch"></p>

<p align="center">
  <a href="https://github.com/unbatch/rmatch/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/unbatch/rmatch/ci.yml?branch=main&label=ci&style=flat-square&labelColor=101418" alt="CI"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.0-ff5a1f?style=flat-square&labelColor=101418" alt="Release v1.0.0"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/rust-1.100%2B-ff5a1f?style=flat-square&labelColor=101418" alt="Rust 1.100+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-ff5a1f?style=flat-square&labelColor=101418" alt="Apache-2.0"></a>
</p>

`rmatch` is a single-binary Rust engine for probabilistic entity resolution and record linkage. It deduplicates and links millions to billions of noisy records on bounded RAM, compiles them into a single memory-mapped `RMATCH01` file for sub-millisecond online matching, and exports resolved entity graphs directly to [`unbatch/rgraph`](https://github.com/unbatch/rgraph).

Every match decision is backed by an explainable Fellegi-Sunter log-odds breakdown, with unsupervised or semi-supervised EM training, term-frequency weighting, hard `cannot-link` vetoes, and anti-chaining clustering.

## Key Capabilities

- **Probabilistic scoring with full explainability**: Fellegi-Sunter linkage with unsupervised or semi-supervised EM (`--labels`), term-frequency adjustments, cross-column swaps, and hard `cannot-link` vetoes for conflicting valid IDs. Every match returns an additive Waterfall JSON breakdown showing why two records linked or were rejected.
- **Multilingual normalization and anti-chaining clustering**: 13 built-in normalizers (cross-script Cyrillic, Qazaq Latin 2021, and ICAO/SWIFT folding, legal-form stripping, and mod-11 Kazakhstan IIN/BIN validation) and 13 string, numeric, date, and geo comparators. Correlation clustering breaks weak chaining bridges without splitting real entities, then produces canonical Golden Records with field lineage.
- **Bounded-RAM batch scale (`--external`)**: streams multi-file Parquet, CSV, TSV, and JSONL inputs through disk-backed merge-sort, partitioned blocking, and streaming index writers. Tested at **10M rows in `1.15 GiB` private RAM** (`3.13 GiB` single-file index), with `u32` record IDs scaling up to `4.29B` rows on one NVMe host.
- **Sub-millisecond `RMATCH01` serving and `rgraph` export**: opens a single CRC32C-verified index via `mmap` in **`< 0.4 ms`** (`87–182 µs` p50 grouped lookups with zero-copy TF tables and 4 KiB page fences), or streams resolved entities straight into an `RGRAPH01` graph via `--emit-rgraph`.
- **Service, CLI, MCP, PPRL, and language bindings**: includes the `rmatch` CLI (11 commands, including `export-review` for Steward active learning), the `rmatchd` HTTP/1.1 daemon (multi-index `/v1/indexes/{name}/...` routing, verified R2/S3 `/admin/sync`, read/admin Bearer & `unbatch-auth` enterprise auth, batch matching, atomic hot-reload, Prometheus metrics, OpenAPI 3.1, embedded Explorer UI), native MCP (`POST /mcp` and stdio `rmatch-mcp`), `rmatch_core::pprl` privacy-preserving HMAC/Bloom linkage, plus Python (zero-copy Arrow for PyArrow, Polars, and DuckDB), 24-symbol C-ABI, Go, and browser WebAssembly bindings. See [`docs/compatibility-v1.md`](docs/compatibility-v1.md) for the frozen `v1.0` contract.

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
| [`crates/rmatch-core`](crates/rmatch-core/README.md) | Core in-memory and `--external` ER engine, normalizers, Fellegi-Sunter scoring, EM, clustering, `RMATCH01` index, and `RGRAPH01` export | Optional `memmap2` (`wasm32`-ready with `--no-default-features`), `serde`, `serde_json`, `toml` |
| [`crates/rmatch-io`](crates/rmatch-io/README.md) | Multi-file streaming Parquet, Arrow `RecordBatch`, CSV, TSV, and JSONL ingest and export | `rmatch-core`, `parquet`, `arrow-array`, `arrow-schema` |
| [`crates/rmatch-cli`](crates/rmatch-cli/README.md) | Standalone `rmatch` CLI (11 commands: `train`, `dedupe`, `link`, `build-index`, `match`, `eval`, `inspect`, `explain`, `report`, `export-review`, `bench`) | `rmatch-core`, `rmatch-io` |
| [`crates/rmatch-service`](crates/rmatch-service/README.md) | `rmatchd` HTTP/1.1 matching daemon (Bearer auth, batch API, hot-reload, Prometheus, OpenAPI 3.1, Explorer UI) and MCP server (`rmatch-mcp`) | `rmatch-core`, `axum`, `tokio`, `serde`, `serde_json`, `toml` |
| [`crates/rmatch-ffi`](crates/rmatch-ffi/README.md) | 24-symbol flat C-ABI (`cdylib` + [`include/rmatch.h`](crates/rmatch-ffi/include/rmatch.h)) | `rmatch-core`, `serde_json` |
| [`crates/rmatch-wasm`](crates/rmatch-wasm/README.md) | `wasm-bindgen` browser engine (`wasm32-unknown-unknown`) and client-side CSV deduplicator demo | `rmatch-core` (`default-features = false`), `wasm-bindgen` |
| [`crates/rmatch-py`](crates/rmatch-py/README.md) | PyO3 (`abi3-py39`) Python bindings with fluent `Model` DSL, presets, Jupyter HTML explain, and zero-copy Arrow interop | `rmatch-core`, `rmatch-io`, `arrow-array` (`ffi`), `pyo3` |
| [`bindings/go`](bindings/go/README.md) | Go SDK (`CGO_ENABLED=0` on Windows via `LazyDLL`, `cgo` on Linux/macOS) | Go stdlib |
| [`examples/`](examples/README.md) & [`benchmarks/`](benchmarks/README.md) | Sample KZ/RU/Latin datasets, `model.toml`, `rmatch -> rgraph` pipeline, and reproducible Splink 5.0 benchmarks | Python (`duckdb`, `splink`) for comparison scripts |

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
