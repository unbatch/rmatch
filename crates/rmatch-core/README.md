# rmatch-core

Core Rust Entity Resolution & Record Linkage kernel — bounded-RAM batch resolution up to billion-row scale (`--external`), zero-copy `RMATCH01` memory-mapped real-time matching (POD TF + `warm_hybrid`), and rich streaming `RGRAPH01` graph snapshot export.

## Features

- **`mmap` (default)**: enables zero-copy file-backed `RmatchIndex::open`, `StreamingRmatchWriter`, and the billion-row `external` pipeline via `memmap2`.
- **`--no-default-features`**: pure Rust with zero OS/mmap dependencies — compiles cleanly to `wasm32-unknown-unknown` (`RmatchIndex::open_bytes`, `RmatchIndex::open_shared`).

## Architecture Overview

| Module | Responsibilities |
|---|---|
| `storage` | Dense `RecordId(u32)` columnar `RecordTable` and flat `StringColumn` (`blob` + `u64` offsets, >4 GiB safe) |
| `region` | Zero-copy `Region<T>` abstraction (`Owned`, `Arc<Mmap>`, `Arc<[u8]>` `Shared`) with `advise_random`, `advise_willneed`, and `prefault` |
| `normalize` | Cross-script `kz_ru_lat`, `phonetic`, `name_tokens`, `opf_strip`, `phone`, `date`, `email` (Gmail dot/plus folding), `id_alnum`, `alias_kz_ru_lat`, and mod-11 Kazakhstan `validate_iin_bin` |
| `similarity` | Stack-buffered `jaro`/`jaro_winkler`/`damerau_levenshtein_sim`, `jaccard_tokens`, `cosine_trigrams`, `monge_elkan`, `alias_best_match`, `numeric_abs_diff`, `relative_numeric_diff`, `date_abs_diff_days`, `geo_haversine_km`, `minhash_signature` |
| `blocking` | Multi-pass `Equi`, `SortedNeighborhood` (zero-clone index sort + external k-way merge-sort), and `MinHashLsh` with stop-token stripping, >5% skew warnings, adaptive 1024-partition bounded-FD spill, and parallel partition scoring |
| `scoring` | Hot-loop `CompiledScorer` (precomputed `base_bf` + log2-odds pre-thresholding), 1-bit `valid_iin_bits`, `swap_column`, unsupervised & semi-supervised Multi-Pass EM (`EmConfig::labeled_pairs`), zero-copy `TfColRef::{Map, Pod}`, hard `cannot-link` vetoes, and Waterfall JSON |
| `cluster` | Lock-free parallel Afforest WCC (`4 * N` bytes), local Anti-Chaining Correlation Clustering with negative-cut bisection, and Golden Record survivorship with lineage |
| `external` | Billion-row disk-backed `ExternalRecordStore`, radix `ExternalTfDict`, O(1)-RAM `ExternalPriorPass`, 8K-chunk streaming `scored_pairs.bin`, file-backed Afforest WCC (`MmapMut`), `stream_golden_records`, and `write_rmatch01_streaming` |
| `index` | Streaming `RMATCH01` writer + zero-copy `mmap` reader (`Full`/`Structural`/`HeaderOnly`), optional zero-copy POD TF sections (`41`–`43`), 4 KiB page-fence blocking, `warm()`/`warm_hybrid()`, and `match_record_grouped` |
| `rgraph_export` | 2-pass flat CSR streaming `RGRAPH01` exporter (`write_rgraph01`, `write_rgraph01_external`) with `NodeAttrs`, `EdgeAttrs`, optional `CANNOT_LINK`, and `KeyRadixIndex` (section 38) |
| `pipeline` | End-to-end orchestration, transitive `cannot-link` harvesting, `O(N)` contingency-table evaluation, and air-gapped HTML report renderer |

## Quick Example

```rust,no_run
use rmatch_core::model::ModelSpec;
use rmatch_core::pipeline::{RunOptions, generate_synthetic_kz_dataset, run_resolution};
use rmatch_core::scoring::{EmConfig, train_em};

let (table, _truth) = generate_synthetic_kz_dataset(1_000, 42);
let base = ModelSpec::default_person_kz();
let trained = train_em(&table, &base, &EmConfig::default())?;
let out = run_resolution(&table, &trained.trained_model, &RunOptions::default())?;
println!("resolved {} records -> {} entities", table.len(), out.clusters.cluster_count());
# Ok::<(), std::io::Error>(())
```

## Documentation & License

- Full architecture & binary format specification: [`docs/architecture.md`](https://github.com/unbatch/rmatch/blob/main/docs/architecture.md)
- Benchmarks (Splink 5.0 + 5M external-memory scale): [`docs/benchmarks.md`](https://github.com/unbatch/rmatch/blob/main/docs/benchmarks.md)
- License: Apache-2.0 ([LICENSE](LICENSE))
