# `rmatch-core`

Columnar and external-memory Entity Resolution and Record Linkage engine for Rust. Implements Fellegi-Sunter scoring, unsupervised and semi-supervised Multi-Pass EM, Term Frequency (TF) adjustment, hard `cannot-link` vetoes, anti-chaining correlation clustering, zero-copy `RMATCH01` memory-mapped indexing, and streaming `RGRAPH01` graph export.

Depends on `serde`, `serde_json`, `toml`, and optional `memmap2`. Compiles to `wasm32-unknown-unknown` with `default-features = false` (buffer-backed `open_bytes` / `open_shared`).

## Installation

```toml
[dependencies]
rmatch-core = "0.1.0"

# Buffer-backed mode without memmap2 (ready for wasm32):
# rmatch-core = { version = "0.1.0", default-features = false }
```

## Quick Example

```rust,no_run
use std::collections::HashMap;
use std::path::Path;

use rmatch_core::index::{RmatchIndex, VerifyMode, write_rmatch01};
use rmatch_core::model::ModelSpec;
use rmatch_core::pipeline::{RunOptions, generate_synthetic_kz_dataset, run_resolution};
use rmatch_core::scoring::{EmConfig, train_em};

fn main() -> std::io::Result<()> {
    let (table, _truth) = generate_synthetic_kz_dataset(1_000, 42);
    let base = ModelSpec::default_person_kz();
    let trained = train_em(&table, &base, &EmConfig::default())?;
    let out = run_resolution(&table, &trained.trained_model, &RunOptions::default())?;

    let path = Path::new("entities.rmatch");
    write_rmatch01(path, "demo", &table, &trained.trained_model, &out.clusters, &out.tf_table, None)?;

    let idx = RmatchIndex::open(path, VerifyMode::Full)?;
    idx.warm_hybrid();
    let query = HashMap::from([("name".to_string(), "Nurlan Akhmetov".to_string())]);
    let (hits, _cands) = idx.match_record_grouped(&query, 5, 0.5);
    println!("clusters={} hits={}", out.clusters.cluster_count(), hits.len());
    Ok(())
}
```

## Modules

| Module | Responsibility |
|---|---|
| `storage` | Dense `RecordId(u32)` columnar `RecordTable` and flat `StringColumn` (`blob` + `u64` offsets, >4 GiB safe) |
| `region` | Zero-copy `Region<T>` (`Owned`, `Arc<Mmap>`, `Arc<[u8]>` `Shared`) with `advise_random`, `advise_willneed`, and `prefault` |
| `normalize` | Cross-script `kz_ru_lat`, `phonetic`, `name_tokens`, `opf_strip`, `phone`, `date`, `email`, `id_alnum`, `alias_kz_ru_lat`, and mod-11 Kazakhstan `validate_iin_bin` |
| `similarity` | Stack-buffered `jaro`, `jaro_winkler`, `damerau_levenshtein_sim`, `jaccard_tokens`, `cosine_trigrams`, `monge_elkan`, `alias_best_match`, `numeric_abs_diff`, `relative_numeric_diff`, `date_abs_diff_days`, `geo_haversine_km`, `minhash_signature` |
| `model` | Declarative `ModelSpec` TOML/JSON schema, domain presets (`person_global`, `person_kz`, `company`, `product`), and `ModelSpec::diagnostics()` |
| `blocking` | Multi-pass `Equi`, `SortedNeighborhood` (zero-clone index sort + external k-way merge-sort), and `MinHashLsh` with `stop_tokens`, >5% skew warnings, adaptive 1024-partition bounded-FD spill, and parallel scoring |
| `scoring` | Hot-loop `CompiledScorer`, 1-bit `valid_iin_bits`, cross-column `swap_column`, unsupervised and semi-supervised EM (`EmConfig::labeled_pairs`), `TfColRef::{Map, Pod}`, hard `cannot-link` vetoes, and Waterfall JSON |
| `cluster` | Lock-free parallel Afforest WCC (`4 * N` bytes), local Anti-Chaining Correlation Clustering with negative-cut bisection, and Golden Record survivorship with lineage |
| `external` | Disk-backed `ExternalRecordStore`, radix `ExternalTfDict`, O(1)-RAM `ExternalPriorPass`, 8K-chunk `scored_pairs.bin`, file-backed Afforest WCC, `stream_golden_records`, and `write_rmatch01_streaming` |
| `index` | Streaming `RMATCH01` writer and zero-copy `mmap` reader (`Full`/`Structural`/`HeaderOnly`), POD TF sections (`41`..`43`), 4 KiB page-fence blocking, `warm()`/`warm_hybrid()`, `match_record_grouped`, `top_clusters` |
| `rgraph_export` | 2-pass flat CSR streaming `RGRAPH01` exporter (`write_rgraph01`, `write_rgraph01_external`) with `NodeAttrs`, `EdgeAttrs`, `MetadataJson` (28), `NodeHotScores` (32), compressed `LabelIndex` (35), and `KeyRadixIndex` (38) |
| `pipeline` | End-to-end orchestration, transitive `cannot-link` harvesting, `O(N)` contingency-table evaluation, and air-gapped HTML report renderer |

## Tests

```bash
cargo test --locked -p rmatch-core
cargo test --locked -p rmatch-core --no-default-features
```

## Documentation

[Architecture](https://github.com/unbatch/rmatch/blob/main/docs/architecture.md) · [RMATCH01 Format](https://github.com/unbatch/rmatch/blob/main/docs/rmatch01-binary-format.md) · [Benchmarks](https://github.com/unbatch/rmatch/blob/main/docs/benchmarks.md)
