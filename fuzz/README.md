# `rmatch` Fuzz Targets (`cargo-fuzz`)

Continuous fuzzing targets exercising untrusted `RMATCH01` binary decoding, all 13 text normalizers & similarity comparators, and the flat `rmatch-ffi` C-ABI surface.

## Targets

| Target | Surface Covered |
|---|---|
| `fuzz_rmatch01_decode` | `RmatchIndex::open_bytes` (`Structural`, `Full`, `HeaderOnly`), `TfTable::from_bytes`, `ModelSpec::from_toml_str`, plus query/entity/cluster reads on any decoded index |
| `fuzz_normalize_similarity` | All 13 `NormalizeMode` variants, `validate_iin_bin`, and all string/numeric/date/geo/MinHash similarity functions |
| `fuzz_ffi_inputs` | `rmatch_index_open_bytes`, `rmatch_normalize_text`, `rmatch_validate_iin_bin`, and match/explain/entity/cluster JSON C-ABI calls |

## Running Locally

Requires nightly Rust and `cargo-fuzz`:

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run fuzz_rmatch01_decode -- -max_total_time=60
cargo +nightly fuzz run fuzz_normalize_similarity -- -max_total_time=60
cargo +nightly fuzz run fuzz_ffi_inputs -- -max_total_time=60
```
