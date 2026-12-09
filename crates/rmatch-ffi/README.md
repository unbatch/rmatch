# `rmatch-ffi`

Flat C-ABI (`cdylib` and [`include/rmatch.h`](include/rmatch.h)) exposing `rmatch-core`'s zero-copy `RMATCH01` memory-mapped index, real-time matching, batch matching, Waterfall explainability, page-cache warming, and KZ/RU/Latin normalizers and IIN/BIN validation to C, C++, Go, and other runtimes.

## Build

```bash
cargo build --locked --release -p rmatch-ffi
# Produces target/release/librmatch_ffi.{so,dylib} or target/release/rmatch_ffi.dll
```

## Exported Symbols (ABI Version `1`)

| Symbol | Role |
|---|---|
| `rmatch_abi_version` | Returns ABI version (`1`) for runtime compatibility verification |
| `rmatch_last_error` | Returns thread-local UTF-8 error message from the last failing call |
| `rmatch_free_string` | Frees any heap-allocated UTF-8 string returned by `rmatch_*` |
| `rmatch_index_open` / `rmatch_index_open_bytes` | Opens an `RMATCH01` index from disk (`mmap`) or an `Arc<[u8]>` byte buffer (`verify_mode`: `0=Structural`, `1=Full`, `2=HeaderOnly`) |
| `rmatch_index_close` | Releases an `RmatchIndexHandle` |
| `rmatch_index_record_count` / `rmatch_index_cluster_count` | Returns indexed record and cluster counts |
| `rmatch_index_stats_json` | Returns JSON provenance, model metadata, and cluster summary |
| `rmatch_index_warm` / `rmatch_index_warm_hybrid` | Prefaults all hot index sections or hybrid fence/TF headers + `MADV_RANDOM` cold blobs |
| `rmatch_index_match_json` / `rmatch_index_match_ppm_json` | Real-time match query (`top_k` in `0..=10_000`, `min_prob` or integer `min_prob_ppm`) |
| `rmatch_index_match_grouped_json` / `rmatch_index_match_grouped_bits_json` | Single-record match with `group_by_cluster` (`0`/`1`); `_bits` variant passes lossless IEEE-754 `uint64_t` bits for Windows `CGO_ENABLED=0` |
| `rmatch_index_match_batch_json` / `rmatch_index_match_batch_bits_json` | Parallel batch match over a JSON array of query objects with `group_by_cluster` |
| `rmatch_index_top_clusters_json` | Returns largest clusters (`limit`, `min_size`) in `O(C log k)` |
| `rmatch_index_explain_ids_json` / `rmatch_index_explain_records_json` | Pairwise Waterfall JSON for two indexed record keys or two arbitrary JSON records |
| `rmatch_index_get_entity_json` / `rmatch_index_get_cluster_json` | Record and cluster attribute/member lookups |
| `rmatch_normalize_text` / `rmatch_validate_iin_bin` | Stateless cross-script normalization and Kazakhstan mod-11 IIN/BIN validation |

## Tests

```bash
cargo test --locked -p rmatch-ffi
```

## Documentation

[Go SDK](https://github.com/unbatch/rmatch/blob/main/bindings/go/README.md) · [Language Bindings](https://github.com/unbatch/rmatch/blob/main/docs/language-bindings.md)
