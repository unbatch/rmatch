# Why `rmatch` & Non-Goals

Entity Resolution (ER) sits at the front door of KYC/AML screening, fraud detection, customer MDM, procurement analytics, and knowledge graph construction. Yet production teams typically end up choosing between two uncomfortable extremes:

1. **Analytical SQL/Python frameworks** (`Splink` on DuckDB/Spark, `Dedupe`, `Zingg`): great for notebooks and batch research, but they require Python/JVM runtimes, explode RAM on skewed blocking keys or large multi-pass joins, rely on naive transitive connected components (causing "mega-cluster snowballs"), and ship **no native real-time serving index** for sub-millisecond API matching.
2. **Heavy proprietary enterprise MDM servers** (`Senzing`, `Quantexa`, legacy MDM suites): strong operational matching, but closed-source, expensive per-record licensing, opaque scoring internals, and complex multi-service infrastructure.

`rmatch` bridges this gap as a **single-binary, Apache-2.0 Rust engine** that runs both **billion-row batch resolution** and **sub-millisecond read-only online matching** from the exact same Fellegi-Sunter model.

---

## Comparison with Existing Engines

| Dimension | `rmatch` | `Splink 5.0` (DuckDB / Spark) | `Zingg` (Spark) | `Dedupe.io` (Python) | `Senzing` (Proprietary) |
|---|---|---|---|---|---|
| **Deployment** | Single static Rust binary (+ Python/Go/C/WASM) | Python + DuckDB or Spark cluster | JVM + Apache Spark | Python process | Commercial runtime + RDBMS |
| **Statistical Model** | Fellegi-Sunter + Multi-Pass EM (unsupervised & semi-supervised) + TF | Fellegi-Sunter + EM + TF | Active-learning ML classifier | Active-learning logistic regression | Proprietary rule/feature engine |
| **Blocking Strategies** | Equi + External SNM + MinHash LSH + `stop_tokens` + skew cap | SQL equi-blocking (manual skew guards) | LSH on Spark | Predicate/canopy blocking | Entity-centric feature index |
| **Anti-Chaining Clustering** | Built-in local Correlation Clustering + `cannot-link` hard vetoes | Transitive WCC (mega-cluster risk) | Connected components | Hierarchical clustering | Incremental entity resolution |
| **Multi-Script (Cyrillic↔Latin)** | Native Rust (`kz_ru_lat`, `phonetic`, `opf_strip`, `alias_kz_ru_lat`, IIN/BIN mod-11) | External Python/SQL UDF required | External preprocessing | External preprocessing | Multilingual built-in |
| **Bounded-RAM Scale** | Native `--external` disk-backed store, 1024-part spill, up to `4.29B` rows/host | DuckDB RAM/spill or Spark cluster | Spark cluster | Small/medium datasets | RDBMS-backed |
| **Real-Time API Serving** | Native `RMATCH01` `mmap` index (`< 0.4 ms` open, `50–240 µs` p50), `rmatchd` + MCP | Batch-oriented (no binary index) | Batch Spark jobs | Batch Python | Real-time streaming API |
| **Explainability** | Structured per-field Waterfall JSON, HTML report, Jupyter `_repr_html_()` | Waterfall charts (Python) | Limited | Weights only | Why/How API |
| **Graph Engine Export** | Native streaming `RGRAPH01` (`--emit-rgraph`) for `unbatch/rgraph` | Export Parquet -> ETL | Export Parquet -> ETL | CSV/SQL | Custom export |
| **License** | Apache-2.0 | MIT | AGPL-3.0 / Commercial | MIT | Proprietary |

---

## Where `rmatch` Shines

1. **Compliance, AML/KYC & Sanctions Screening**: Native Cyrillic↔Latin transliteration (`kz_ru_lat`), legal-form stripping (`opf_strip`), multi-valued alias matching (`alias_kz_ru_lat` + `alias_best_match`), strict mod-11 Kazakhstan IIN/BIN validation with hard `cannot-link` vetoes, and audit-ready Waterfall explanations for every match decision.
2. **High-Throughput Single-Host Batch ER**: `170k–550k rec/s` in memory and bounded-RAM `--external` out-of-core execution (`47–168 MiB` private heap on `2M–5M` rows, projecting cleanly to `1B+` rows on a single `16–64 GiB` NVMe machine — no Spark cluster required).
3. **Sub-Millisecond Online Matching Services**: Compile batch output into a single read-only `RMATCH01` file and serve `POST /v1/match` and `POST /v1/match/batch` via `rmatchd`, Go, Python, C, or Rust at `30–240 µs` p50 with `< 0.4 ms` cold open.
4. **Zero-Trust Air-Gapped Environments**: Self-contained HTML reports (`rmatch report`), embedded Explorer UI (zero CDN assets), and client-side WebAssembly (`rmatch-wasm`) where zero PII ever leaves the user's browser.
5. **Direct Graph Pipelines (`rmatch -> rgraph`)**: Stream resolved `GoldenEntity`, `SourceRecord`, and shared `Attribute` nodes (plus `POSSIBLE_MATCH` and optional `CANNOT_LINK` edges) directly into a verified `RGRAPH01` snapshot for hop-constrained pathfinding and AML bridge discovery in `rgraph`.

---

## Non-Goals

`rmatch` intentionally keeps its scope sharp and does **not** target:

- **Online mutable OLTP entity stores**: `RMATCH01` indexes are immutable, read-only, CRC32C-verified snapshots. Live updates follow an immutable-rebuild + atomic `POST /admin/reload` workflow rather than mutable row locks or distributed consensus.
- **Distributed multi-node Spark/Ray orchestration**: Modern single NVMe hosts with 16–64 GiB RAM easily resolve hundreds of millions to `1B+` records via `--external` without cluster operational overhead. If you need multi-petabyte horizontal sharding across dozens of nodes, partition upstream by coarse shard key (e.g., country/tenant/entity type) and run `rmatch` per shard.
- **Opaque deep-learning black-box scorers**: Every decision in `rmatch` produces an exact additive log2-odds Waterfall trace across interpretable rules. Dense embedding similarity (planned as an optional Tier C comparator) will appear as an explicit, bounded Fellegi-Sunter comparison level rather than replacing the probabilistic model.
- **General-purpose ETL or SQL query engine**: Use DuckDB, Polars, or Arrow for arbitrary joins and aggregations; hand clean or raw Arrow streams (`__arrow_c_stream__`) or Parquet shards directly to `rmatch`.
