# Getting Started

This guide takes you from zero to running batch deduplication, cross-source watchlist linkage, EM parameter training, real-time `RMATCH01` matching, the embedded Waterfall Explorer UI (`rmatchd`), and `rmatch -> rgraph` graph export in 5 minutes.

## Prerequisites

- **Rust**: `1.100+` (`edition = "2024"`, `rust-version = "1.100"`).
- **Optional**:
  - Python `3.9+` + `maturin` + `pyarrow` (for `rmatch-py` and benchmark scripts)
  - Go `1.22+` (for `bindings/go`)
  - `wasm-pack` + `wasm32-unknown-unknown` target (for `rmatch-wasm`)
  - Docker (for containerized `rmatch` / `rmatchd` / `rmatch-mcp` deployment)

---

## 1. Build Binaries

```bash
git clone https://github.com/unbatch/rmatch.git
cd rmatch

# Standalone CLI (CSV, TSV, JSONL, Parquet, Arrow, --external billion-row mode)
cargo build --locked --release -p rmatch-cli

# Production HTTP service (rmatchd), embedded Explorer UI, and stdio MCP server (rmatch-mcp)
cargo build --locked --release -p rmatch-service

# Flat C-ABI shared library (rmatch_ffi.dll / librmatch_ffi.so / librmatch_ffi.dylib)
cargo build --locked --release -p rmatch-ffi
```

All release binaries land in `target/release/`:
- `target/release/rmatch` (`rmatch.exe` on Windows)
- `target/release/rmatchd`
- `target/release/rmatch-mcp`

---

## 2. Deduplicate the Bundled Example Dataset

The [`examples/`](https://github.com/unbatch/rmatch/blob/main/examples/README.md) directory ships a realistic multi-script CRM sample (`examples/entities_crm.csv`), a sanctions watchlist (`examples/sanctions_watchlist.csv`), and a declarative model (`examples/model_kz_entities.toml`).

```bash
# Run full batch deduplication + Golden Records + RMATCH01 index + RGRAPH01 graph + HTML report
./target/release/rmatch dedupe \
  --input examples/entities_crm.csv \
  --model examples/model_kz_entities.toml \
  --out-clusters out/clusters.csv \
  --out-pairs out/pairs.parquet \
  --out-golden out/golden.parquet \
  --out-index out/entities.rmatch \
  --emit-rgraph out/entities.rgraph \
  --report out/report.html \
  --train-em
```

Inspect what was produced:

```bash
# Verify header, directory, and every section's CRC32C checksum on the RMATCH01 index
./target/release/rmatch inspect out/entities.rmatch --verify

# If you have sibling `rgraph` installed, verify the exported entity graph too
rgraph inspect out/entities.rgraph --verify
```

Open `out/report.html` in any browser (100% air-gapped, zero external scripts or CDNs) to inspect cluster size distributions, score histograms, blocking telemetry, and Waterfall explanations.

---

## 3. Link Across Two Sources (CRM × Watchlist)

Use `rmatch link` to compare records **strictly across** two inputs (`source(a) != source(b)`):

```bash
./target/release/rmatch link \
  --left examples/entities_crm.csv \
  --right examples/sanctions_watchlist.csv \
  --left-source crm \
  --right-source sanctions \
  --model examples/model_kz_entities.toml \
  --out-pairs out/watchlist_hits.csv \
  --out-clusters out/watchlist_clusters.csv
```

---

## 4. Real-Time Matching & Explainability from the CLI

Query the compiled `out/entities.rmatch` index directly from the terminal:

```bash
# Single real-time query grouped by resolved cluster
./target/release/rmatch match \
  --index out/entities.rmatch \
  --group-by-cluster \
  --top-k 5 \
  --min-prob 0.50 \
  --record '{"name":"Nurlan Akhmetov","dob":"1990-05-14","phone":"8 (701) 555-12-34"}'

# Streaming JSONL batch matching over stdin
printf '%s\n%s\n' \
  '{"name":"Нұрлан Ахметов","phone":"+77015551234"}' \
  '{"name":"TOO KazTransOil","city":"Astana"}' \
  | ./target/release/rmatch match --index out/entities.rmatch --group-by-cluster
```

Explain **why** two specific records matched (or were vetoed) with a full per-field Waterfall JSON breakdown:

```bash
# Explain two inline JSON records (no index required)
./target/release/rmatch explain \
  --model examples/model_kz_entities.toml \
  --record-a '{"name":"Нұрлан Ахметов","dob":"1990-05-14","phone":"+77015551234"}' \
  --record-b '{"name":"Nurlan Akhmetov","dob":"14.05.1990","phone":"8 (701) 555-12-34"}'

# Or explain two indexed record keys using the index's TF table
./target/release/rmatch explain \
  --index out/entities.rmatch \
  --left crm_01 \
  --right crm_02
```

---

## 5. Launch `rmatchd` & Embedded Waterfall Explorer UI

Serve `out/entities.rmatch` over HTTP/1.1 with embedded Web UI, Prometheus metrics, OpenAPI 3.1, and MCP `2025-03-26`:

```bash
./target/release/rmatchd \
  --index out/entities.rmatch \
  --bind 127.0.0.1:8090 \
  --warm-hybrid
```

- Open **`http://127.0.0.1:8090/`** in your browser for the interactive **Waterfall & Cluster Explorer UI**.
- Test the real-time JSON API with `curl`:

```bash
curl -s http://127.0.0.1:8090/v1/match \
  -H 'Content-Type: application/json' \
  -d '{
    "record": {"name": "Nurlan Akhmetov", "dob": "1990-05-14", "phone": "87015551234"},
    "top_k": 5,
    "min_probability": 0.5,
    "group_by_cluster": true
  }'
```

---

## 6. Scaling to Millions or Billions of Rows (`--external`)

When input tables exceed available RAM (10M to 1B+ rows), train `m`/`u` probabilities on a sample first, then run `--external` over multi-file Parquet/CSV/JSONL globs with bounded memory:

```bash
# Step 1: Train calibrated Fellegi-Sunter m/u probabilities (optional semi-supervised --labels)
./target/release/rmatch train \
  --input "data/shard_001.parquet" \
  --model examples/model_kz_entities.toml \
  --out trained_model.toml

# Step 2: Run bounded-RAM external-memory dedupe across all shards
./target/release/rmatch dedupe \
  --external \
  --input "data/shard_*.parquet" \
  --model trained_model.toml \
  --memory-budget-mb 512 \
  --spill-dir /mnt/nvme/rmatch_spill \
  --out-clusters out/clusters.parquet \
  --out-golden out/golden.parquet \
  --out-index out/prod.rmatch \
  --emit-rgraph out/prod.rgraph
```

---

## 7. Quickstart with Docker

Build the multi-stage container image shipping `rmatchd`, `rmatch`, and `rmatch-mcp`:

```bash
docker build -t rmatch:local .

# Run CLI commands
docker run --rm -v "$PWD/examples:/data:ro" -v "$PWD/out:/out" \
  --entrypoint rmatch rmatch:local \
  build-index --input /data/entities_crm.csv --model /data/model_kz_entities.toml --out /out/entities.rmatch

# Serve the index with Bearer auth and hybrid warmup
docker run --rm -p 8090:8090 -v "$PWD/out:/out:ro" \
  -e RMATCH_API_KEY="replace-with-strong-secret-token" \
  rmatch:local --index /out/entities.rmatch --bind 0.0.0.0:8090 --warm-hybrid --trusted-open
```

---

## Next Steps

- Author custom models and learn every CLI flag in [Model & CLI Reference](model-and-cli-reference.md).
- Use `rmatch` from Python (PyArrow/Polars/DuckDB), Rust, Go, C, or WebAssembly in [Language Bindings](language-bindings.md).
- Configure production auth, hot-reload, metrics, and LLM agent MCP tools in [HTTP Service & MCP](service.md).
