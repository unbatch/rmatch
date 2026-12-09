<p align="center"><img src="assets/banner.png" alt="rmatch"></p>

`rmatch` is a single-binary Rust Entity Resolution & Record Linkage engine implementing Fellegi-Sunter probabilistic linkage, Multi-Pass Semi-Supervised Expectation-Maximization (EM), Term Frequency (TF) adjustments, Anti-Chaining Correlation Clustering, Golden Record survivorship, and sub-millisecond read-only real-time matching over a single memory-mapped `RMATCH01` file.

It scales from zero-dependency browser WebAssembly deduplication to **billion-row external-memory batch resolution** (`--external`, `RecordId(u32)` ceiling `4.29B` rows on bounded RAM), and exports rich entity graphs directly to [`unbatch/rgraph`](https://github.com/unbatch/rgraph) (`RGRAPH01`).

## Where to Start

| Goal | Recommended Pages |
|---|---|
| Decide whether `rmatch` fits your workload vs. Splink, Zingg, or Senzing | [Why rmatch & Non-Goals](why-rmatch.md) |
| Run your first dedupe, link, EM training, and `rmatchd` demo in 5 minutes | [Getting Started](getting-started.md) |
| Author `model.toml`, tune blocking/comparators, and look up all 10 CLI commands | [Model & CLI Reference](model-and-cli-reference.md) |
| Understand the external-memory pipeline, anti-chaining, and `RMATCH01` layout | [Architecture](architecture.md), [RMATCH01 Binary Format](rmatch01-binary-format.md) |
| Deploy `rmatchd`, Bearer auth, hot-reload, Prometheus metrics, or MCP `2025-03-26` | [HTTP Service & MCP](service.md) |
| Embed `rmatch` from Rust, Python (Arrow/Polars/DuckDB), C, Go, or WebAssembly | [Language Bindings](language-bindings.md) |
| Stream resolved entity graphs into `rgraph` or deduplicate EU TED procurement nodes | [Graph Export & rgraph](graph-export-and-rgraph.md) |
| Review head-to-head `rmatch` vs `Splink 5.0` benchmarks and 10M / 1B-row scaling | [Benchmarks & Scaling](benchmarks.md) |
| Review threat model, untrusted index checks, and production runbooks | [Security & Operations](security-and-operations.md) |
| Track shipped milestones and Tier C plans | [Roadmap](roadmap.md) |

## Design Trade-offs

`rmatch` separates offline batch resolution and index compilation from online real-time matching:

- **What it optimizes for**: single-host speed (`170k–550k rec/s`), bounded RAM via `--external` disk-spilling merge-sort and 1024-partition hashing (`47–168 MiB` private heap on `2M–5M` rows), `< 0.4 ms` `HeaderOnly` `mmap` open via zero-copy POD TF sections, `30–240 µs` p50 online match latency, native Cyrillic↔Latin + international normalization, and audit-grade Waterfall JSON explainability.
- **How live updates work**: run batch `rmatch dedupe --external --out-index next.rmatch` (or `rmatch build-index --external`), verify integrity with CRC32C, and swap the active index in `rmatchd` with zero downtime via `POST /admin/reload`.
- **What stays out of scope**: online mutable write-through entity graph databases (for interactive graph traversal over resolved entities, stream `--emit-rgraph` into `rgraph`), distributed multi-host Spark/Ray clusters, and opaque black-box ML scorers without per-field explainability. See [Why rmatch & Non-Goals](why-rmatch.md) for a detailed comparison.
