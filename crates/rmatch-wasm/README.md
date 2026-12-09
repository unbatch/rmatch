# rmatch-wasm

WebAssembly (`wasm-bindgen`) bindings for `rmatch-core` (`default-features = false`, zero OS/mmap dependencies) plus a zero-trust client-side browser CSV deduplicator demo in [`demo/`](demo/index.html).

Zero PII leaves the user's browser — normalization, blocking, EM training, Fellegi-Sunter scoring, anti-chaining clustering, Waterfall explainability, and Golden CSV export all execute locally inside WebAssembly.

## Exported JS API

- `dedupe_csv_json(csv_text, model_toml, run_em)`: parses RFC-4180 CSV (respecting `model.id_column`), runs optional Multi-Pass EM and resolution, and returns JSON containing `summary`, `blocking`, `top_clusters`, `waterfalls`, `golden_records`, and `golden_csv`.
- `new WasmRmatchIndex(bytes, verify_full)`: opens an `RMATCH01` byte buffer (`Uint8Array`) with `.record_count`, `.cluster_count`, `.match_json(query_json, top_k, min_prob)`, and `.cluster_json(cluster_id)`.
- `normalize_text(mode, input)` and `validate_iin_bin_json(input)`: stateless browser utilities.

## Build & Demo

```bash
# Verify wasm32 compilation directly with cargo
cargo build --locked --release --target wasm32-unknown-unknown -p rmatch-wasm

# Generate browser ES module bundle for demo/
wasm-pack build crates/rmatch-wasm --target web --out-dir demo/pkg
```

The interactive demo (`demo/index.html` + `demo/app.js`) supports drag-and-drop CSV files, Waterfall Bayes-factor bar charts, and Golden CSV download.

## License

Apache-2.0 ([LICENSE](LICENSE))
