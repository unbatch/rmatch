# rmatch-ffi

Flat C-ABI (`cdylib` + [`include/rmatch.h`](include/rmatch.h)) exposing `rmatch-core`'s zero-copy `RMATCH01` memory-mapped index, Fellegi-Sunter real-time matching, Waterfall explainability, and KZ/RU/Lat normalizers & IIN/BIN validation to C, C++, Go, and other runtimes.

## Exported Symbols (ABI Version `1`)

| Symbol | Role |
|---|---|
| `rmatch_abi_version` | Returns ABI version (`1`) for runtime compatibility verification |
| `rmatch_last_error` | Returns thread-local UTF-8 error message from the last failing call |
| `rmatch_free_string` | Frees any heap-allocated UTF-8 string returned by `rmatch_*` |
| `rmatch_index_open` / `rmatch_index_open_bytes` | Opens an `RMATCH01` index from disk (`mmap`) or an in-memory byte buffer (`verify_mode`: `0=Structural`, `1=Full`, `2=HeaderOnly`) |
| `rmatch_index_close` | Releases an `RmatchIndexHandle` |
| `rmatch_index_record_count` / `rmatch_index_cluster_count` | Returns indexed record and cluster counts |
| `rmatch_index_stats_json` | Returns JSON provenance, model metadata, and cluster summary |
| `rmatch_index_match_json` | Real-time match query returning ranked hits + Waterfall JSON (`min_prob` validated finite, `top_k` capped `1..=10_000`) |
| `rmatch_index_match_ppm_json` | Pure-integer variant (`min_prob_ppm` in `0..=1_000_000`) eliminating float-register ABI differences for Windows `CGO_ENABLED=0` |
| `rmatch_index_explain_ids_json` | Pairwise Waterfall JSON for two indexed record keys |
| `rmatch_index_get_entity_json` / `rmatch_index_get_cluster_json` | Record and cluster lookups |
| `rmatch_normalize_text` / `rmatch_validate_iin_bin` | Stateless cross-script normalization and Kazakhstan mod-11 IIN/BIN validation |

## Build

```bash
cargo build --release -p rmatch-ffi
# Produces target/release/librmatch_ffi.{so,dylib} or target/release/rmatch_ffi.dll
```

## License

Apache-2.0 ([LICENSE](LICENSE))
