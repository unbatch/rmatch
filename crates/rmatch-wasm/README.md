# `rmatch-wasm`

WebAssembly (`wasm-bindgen`) bindings for `rmatch-core` (`default-features = false`, zero OS or `mmap` dependencies) plus a client-side browser CSV deduplicator demo in [`demo/`](demo/index.html).

All execution happens locally inside the browser tab: normalization, blocking, EM training, Fellegi-Sunter scoring, anti-chaining clustering, Waterfall explainability, and Golden CSV export run without sending PII over the network.

## Exported JS API

| Export | Description |
|---|---|
| `dedupe_csv_json(csv_text, model_toml, run_em)` | Parses RFC-4180 CSV (respecting `model.id_column`, rejecting unclosed quotes or duplicate headers), runs optional Multi-Pass EM and `Dedupe` resolution, and returns `summary`, `blocking`, `top_clusters`, `waterfalls`, `golden_records`, and `golden_csv` |
| `preset_model_json(name)` / `preset_model_toml(name)` | Returns a domain preset (`person_kz`, `person_global`, `company`, `product`) as JSON or TOML |
| `model_diagnostics_json(model_toml)` | Runs `ModelSpec::diagnostics()` to warn on correlated columns or weak blocking |
| `new WasmRmatchIndex(bytes, verify_full)` | Opens an `RMATCH01` byte buffer (`Uint8Array`) via zero-copy `open_shared` |
| `idx.record_count` / `idx.cluster_count` | Indexed record and cluster counts |
| `idx.match_json(query_json, top_k, min_prob)` | Single-record real-time match (`top_k == 0` returns empty hits + candidate count) |
| `idx.match_grouped_json(query_json, top_k, min_prob, group_by_cluster)` | Cluster-grouped real-time match returning highest-scoring representative per cluster |
| `idx.stats_json()` / `idx.top_clusters_json(limit, min_size)` | Index provenance/model summary and largest clusters (`O(C log k)`) |
| `idx.get_entity_json(key_or_id)` / `idx.cluster_json(cluster_id)` | Record attribute lookup and cluster member list |
| `idx.explain_ids_json(left_key, right_key)` / `idx.explain_records_json(rec_a_json, rec_b_json)` | Pairwise Waterfall breakdown using the index's model and TF table |
| `normalize_text(mode, input)` / `validate_iin_bin_json(input)` | Stateless cross-script normalizer and mod-11 Kazakhstan IIN/BIN validator |

## Build & Demo

```bash
# Verify wasm32 compilation with cargo
cargo build --locked --release --target wasm32-unknown-unknown -p rmatch-wasm

# Generate browser ES module bundle for demo/
wasm-pack build crates/rmatch-wasm --target web --out-dir demo/pkg
```

The interactive demo (`demo/index.html` and `demo/app.js`) supports drag-and-drop CSV files, preset model selection, optional Multi-Pass EM, TF/VETO Waterfall bar charts, and Golden CSV download.

## Documentation

[Language Bindings](https://github.com/unbatch/rmatch/blob/main/docs/language-bindings.md) · [Security Policy](https://github.com/unbatch/rmatch/blob/main/SECURITY.md)
