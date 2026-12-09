# Language Bindings

`rmatch` exposes first-class bindings across **Rust**, **Python** (zero-copy Arrow C Stream for PyArrow, Polars, DuckDB, and Pandas), **C-ABI**, **Go**, and **WebAssembly**.

---

## 1. Embedded Rust (`rmatch-core` & `rmatch-io`)

Add `rmatch-core` (and optionally `rmatch-io` for Parquet/CSV/JSONL streaming) to `Cargo.toml`:

```toml
[dependencies]
rmatch-core = { path = "crates/rmatch-core" }
rmatch-io = { path = "crates/rmatch-io" }
```

### Batch Deduplication & Online Matching

```rust
use std::collections::HashMap;
use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_core::model::ModelSpec;
use rmatch_core::pipeline::{RunOptions, run_resolution};
use rmatch_io::read_table;

fn main() -> std::io::Result<()> {
    let model = ModelSpec::default_person_kz();
    for warn in model.diagnostics() {
        eprintln!("model diagnostic: {warn}");
    }

    let table = read_table(std::path::Path::new("examples/entities_crm.csv"), "crm", model.id_column.as_deref())?;
    let out = run_resolution(&table, &model, &RunOptions::default())?;

    // Write verified single-file RMATCH01 index
    let idx_mem = RmatchIndex::build("crm_prod", &table, &model, &out.clusters, out.blocking_stats);
    idx_mem.write_to_path(std::path::Path::new("entities.rmatch"))?;

    // Open with <1 ms HeaderOnly mmap & hybrid NVMe warmup
    let idx = RmatchIndex::open("entities.rmatch", VerifyMode::HeaderOnly)?;
    idx.warm_hybrid();

    let mut query = HashMap::new();
    query.insert("name".to_string(), "Nurlan Akhmetov".to_string());
    query.insert("phone".to_string(), "87015551234".to_string());

    let resp = idx.match_record_grouped(&query, 5, 0.50, true);
    println!("evaluated={} hits={}", resp.candidates_evaluated, resp.hits.len());
    Ok(())
}
```

### Zero-Copy In-Memory Sharing (`open_shared`)

For multi-threaded services loading an `RMATCH01` byte buffer from object storage without touching local disk:

```rust
use std::sync::Arc;
use rmatch_core::index::{RmatchIndex, VerifyMode};

let buf: Arc<[u8]> = Arc::from(std::fs::read("entities.rmatch")?);
let idx = RmatchIndex::open_shared(buf, VerifyMode::Full)?;
```

---

## 2. Python (`rmatch-py`, PyO3 `abi3-py39` + Zero-Copy Arrow)

`rmatch-py` exchanges data with **PyArrow**, **Polars**, **DuckDB**, and **Pandas** via the standard Arrow C Stream protocol (`__arrow_c_stream__`) — zero Python row loops.

### Build & Install from Source

```bash
pip install maturin pyarrow pytest
maturin develop --manifest-path crates/rmatch-py/Cargo.toml --release
```

### Fluent `Model` DSL & Presets

Start from any built-in preset (`Model.person_global()`, `Model.person_kz()`, `Model.company()`, `Model.product()`) or `Model.builder("custom")`. Every method returns a new immutable `Model`:

```python
import pyarrow as pa
import rmatch

model = (
    rmatch.Model.builder("customer_er")
    .id_column("id")
    .display_column("full_name")
    .thresholds(match=0.85, review=0.50, prior_lambda=0.001)
    .anti_chaining(enabled=True, cut_threshold=0.65, missing_edge_penalty=0.10)
    .block_equi("phone_dob", [
        {"column": "phone", "normalizer": "phone", "suffix_len": 10},
        {"column": "dob", "normalizer": "date"},
    ], max_block_size=200)
    .block_snm("snm_name", "full_name", normalizer="kz_ru_lat", window=8)
    .block_lsh("lsh_name", "full_name", normalizer="kz_ru_lat", num_hashes=32, bands=8)
    .compare("full_name", "full_name", comparator="monge_elkan", normalizer="kz_ru_lat")
    .compare("dob", "dob", comparator="date_tolerance_days", normalizer="date")
    .compare("phone", "phone", comparator="exact", normalizer="phone")
    .compare("email", "email", comparator="exact", normalizer="email")
    .survivorship("full_name", "longest")
    .rgraph_attributes(["phone", "email"], emit_cannot_link=True)
    .build()
)

# Inspect correlated-column / configuration warnings before running
print(model.diagnostics())
```

### Batch Dedupe, Link, Semi-Supervised EM & Jupyter Explain

```python
import duckdb
import rmatch

# Works directly with DuckDB relations, Polars DataFrames, PyArrow Tables, or Pandas
rel = duckdb.sql("SELECT * FROM read_csv('examples/entities_crm.csv')")

# 1. Train EM (optionally pass labeled_pairs=[(left_id, right_id, is_match), ...])
trained = rmatch.train(rel, model=rmatch.Model.person_kz())
# In Jupyter notebooks, `trained` renders an HTML convergence table via _repr_html_()!

# 2. Deduplicate -> zero-copy Arrow tables (.clusters, .pairs, .golden) + RMATCH01 + RGRAPH01
res = rmatch.dedupe(
    rel,
    model=trained.model,
    out_index_path="out/entities.rmatch",
    emit_rgraph_path="out/entities.rgraph",
)
print(res.summary)
print(res.clusters.to_pandas().head())
print(res.golden.to_pandas().head())

# 3. Cross-source linkage (CRM x Sanctions Watchlist)
watch = duckdb.sql("SELECT * FROM read_csv('examples/sanctions_watchlist.csv')")
link_res = rmatch.link(rel, watch, model=trained.model)

# 4. Pairwise Waterfall explain (renders colored HTML table in Jupyter via _repr_html_())
wf = rmatch.explain(
    {"name": "Нұрлан Ахметов", "phone": "+77015551234"},
    {"name": "Nurlan Akhmetov", "phone": "8 (701) 555-12-34"},
    model=trained.model,
)
print(wf["decision"], wf["match_probability"])
```

### Real-Time `RMATCH01` Index in Python (GIL-Free Parallel Batch)

```python
with rmatch.Index.open("out/entities.rmatch", verify_mode="header_only") as idx:
    idx.warm_hybrid()

    # Single query grouped by cluster
    hits = idx.match(
        {"name": "Nurlan Akhmetov", "dob": "1990-05-14"},
        top_k=5,
        min_probability=0.5,
        group_by_cluster=True,
    )

    # Parallel multi-core batch matching (releases Python GIL across `std::thread::scope` workers)
    batch = idx.match_batch(
        [{"name": "Nurlan Akhmetov"}, {"name": "TOO KazTransOil"}],
        top_k=3,
        group_by_cluster=True,
    )

    # Inspect largest clusters, entities, or pairwise Waterfall using index TF table
    top = idx.top_clusters(limit=10, min_size=2)
    explanation = idx.explain_ids("crm_01", "crm_02")
    inline_wf = idx.explain_records({"name": "Нұрлан Ахметов"}, {"name": "Nurlan Akhmetov"})

# Load from TOML string & standalone utilities
model_from_toml = rmatch.Model.from_toml_str(open("examples/model_kz_entities.toml").read())
print(rmatch.normalize_text("kz_ru_lat", "Нұрлан Ахметов"))
print(rmatch.validate_iin_bin("900514350123"))
```

---

## 3. C-ABI (`rmatch-ffi`)

Build the shared library (`librmatch_ffi.so`, `librmatch_ffi.dylib`, or `rmatch_ffi.dll`):

```bash
cargo build --locked --release -p rmatch-ffi
```

Header: [`crates/rmatch-ffi/include/rmatch.h`](https://github.com/unbatch/rmatch/blob/main/crates/rmatch-ffi/include/rmatch.h) (`RMATCH_ABI_VERSION = 1`).

### Exported Symbols

| Symbol | Description |
|---|---|
| `rmatch_abi_version()` | Returns `1` |
| `rmatch_last_error()` | Thread-local error message string after a `NULL` return |
| `rmatch_free_string(ptr)` | Free any `char*` returned by `rmatch_ffi` |
| `rmatch_index_open(path, verify_mode)` | Open `RMATCH01` file (`0` = Structural, `1` = Full, `2` = HeaderOnly) |
| `rmatch_index_open_bytes(data, len, verify_mode)` | Open `RMATCH01` from an in-memory buffer |
| `rmatch_index_close(handle)` | Close handle and unmap index |
| `rmatch_index_record_count(handle)` / `rmatch_index_cluster_count(handle)` | Index counts |
| `rmatch_index_stats_json(handle)` | JSON with `provenance`, `model_name`, `columns`, `sources`, and `cluster_summary` |
| `rmatch_index_warm(handle)` / `rmatch_index_warm_hybrid(handle)` | Page-cache warming (full prefault or hybrid hot fences + `MADV_RANDOM`) |
| `rmatch_index_match_json(handle, query_json, top_k, min_prob)` | Real-time matching (`double` probability) |
| `rmatch_index_match_ppm_json(handle, query_json, top_k, min_prob_ppm)` | Real-time matching (`uint32_t` parts-per-million) |
| `rmatch_index_match_grouped_json` / `rmatch_index_match_grouped_bits_json` | Real-time matching with `group_by_cluster` (`double` or lossless IEEE-754 `uint64_t` bits) |
| `rmatch_index_match_batch_json` / `rmatch_index_match_batch_bits_json` | Parallel batch matching (`double` or IEEE-754 `uint64_t` bits) with `group_by_cluster` |
| `rmatch_index_top_clusters_json(handle, limit, min_size)` | Largest resolved clusters (`O(C log k)`) |
| `rmatch_index_explain_ids_json(handle, left_key, right_key)` | Waterfall JSON for two indexed keys |
| `rmatch_index_explain_records_json(handle, record_a_json, record_b_json)` | Waterfall JSON for two inline JSON records using index TF table |
| `rmatch_index_get_entity_json(handle, key_or_id)` | Entity record view JSON |
| `rmatch_index_get_cluster_json(handle, cluster_id)` | Cluster view JSON |
| `rmatch_normalize_text(mode, input)` | Standalone text normalization (all 13 modes) |
| `rmatch_validate_iin_bin(input)` | Kazakhstan 12-digit IIN/BIN mod-11 validation & metadata JSON |

---

## 4. Go SDK (`bindings/go`)

- **Windows**: `CGO_ENABLED=0` (loads `rmatch_ffi.dll` dynamically via `syscall.LazyDLL`, zero C compiler required).
- **Linux / macOS**: `CGO_ENABLED=1` (loads `librmatch_ffi.so` / `librmatch_ffi.dylib` via `dlopen`). Set `RMATCH_FFI_LIB=/path/to/librmatch_ffi.so` if the library is not on the default search path.

```go
package main

import (
    "fmt"
    "log"

    rmatch "github.com/unbatch/rmatch/bindings/go"
)

func main() {
    idx, err := rmatch.Open("out/entities.rmatch", rmatch.VerifyHeaderOnly)
    if err != nil {
        log.Fatal(err)
    }
    defer idx.Close()
    idx.WarmHybrid()

    resp, err := idx.MatchGrouped(map[string]string{
        "name":  "Nurlan Akhmetov",
        "phone": "87015551234",
    }, 5, 0.50, true)
    if err != nil {
        log.Fatal(err)
    }
    fmt.Printf("evaluated=%d hits=%d\n", resp.CandidatesEvaluated, len(resp.Hits))

    // Also available: idx.Warm(), idx.Match(...), idx.MatchBatch(...), idx.TopClusters(...), idx.ExplainRecords(...)
    norm, _ := rmatch.NormalizeText("kz_ru_lat", "Нұрлан Ахметов")
    iin, _ := rmatch.ValidateIinBin("900514350123")
    fmt.Println(norm, iin.Valid)
}
```

Run tests locally:

```bash
cd bindings/go
RMATCH_FFI_LIB=../../target/release/librmatch_ffi.so \
RMATCH_TEST_INDEX=../../out/entities.rmatch \
go test -v ./...
```

---

## 5. WebAssembly (`rmatch-wasm`)

`rmatch-wasm` compiles `rmatch-core` with `--no-default-features` to `wasm32-unknown-unknown` for **zero-trust client-side Entity Resolution** — CSV files and `RMATCH01` indexes are processed 100% locally in the browser with zero PII transmitted to any server.

```bash
cargo build --locked --release --target wasm32-unknown-unknown -p rmatch-wasm
# Or build JS/TS bindings with wasm-pack:
wasm-pack build crates/rmatch-wasm --target web --release
```

### Browser JavaScript Example

```js
import init, {
  dedupe_csv_json,
  preset_model_toml,
  model_diagnostics_json,
  normalize_text,
  validate_iin_bin_json,
  WasmRmatchIndex,
} from "./pkg/rmatch_wasm.js";

await init();

// 1. Deduplicate an uploaded CSV 100% client-side (auto, preset, or custom model.toml)
const presetToml = preset_model_toml("person_kz");
const result = JSON.parse(dedupe_csv_json(csvText, presetToml, true));
console.log(result.summary, result.top_clusters, result.golden_csv);

// 2. Load a read-only RMATCH01 index into the browser for sub-ms matching & explainability
const bytes = new Uint8Array(await (await fetch("/entities.rmatch")).arrayBuffer());
const idx = new WasmRmatchIndex(bytes, true); // verify_full = true
const hits = JSON.parse(idx.match_grouped_json(JSON.stringify({ name: "Nurlan Akhmetov" }), 5, 0.5, true));
const topClusters = JSON.parse(idx.top_clusters_json(10, 2));
const wf = JSON.parse(idx.explain_ids_json("crm_01", "crm_02"));
console.log(hits, topClusters, wf);
idx.free();
```
