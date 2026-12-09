# rmatch Benchmarks

Reproducible accuracy (Precision / Recall / F1 / PR-AUC), throughput, Peak RSS & Private Heap, external spill parity, and `RMATCH01` online latency benchmarks using **only public, open or synthetic datasets**.

## Scripts

1. **[`eval_open_datasets.py`](eval_open_datasets.py)** — 5-suite head-to-head benchmark of `rmatch` vs `Splink 5.0 (DuckDB)`:
   - **Suite 1**: `historical_50k` (`50,578` rows, `5,156` clusters, MIT) & `febrl4a/4b` (`5k × 5k`, MIT).
   - **Suite 2**: Leipzig `DBLP-ACM`, `DBLP-Scholar`, and `Amazon-GoogleProducts` (CC-BY-4.0).
   - **Suite 3**: OpenSanctions `pairs-20251209.json.gz` Slice 3A (`42,638` entities, `25,998` strictly Cyrillic-vs-Latin judged pairs with native `AliasKzRuLat`/`AliasBestMatch`).
   - **Suite 4**: Leipzig `MusicBrainz 200K` (`193,750` rows) & `MusicBrainz 2M` (`1,937,500` rows, 5 sources, exact `CID` GT) including `--force-spill --memory-budget-mb 16` parity, EM-trained `--external` mode, and `RMATCH01` `HeaderOnly` open + `warm_hybrid` + grouped mixed hit/miss online match latency.
   - **Suite 5**: `2M` & `5M` synthetic Cyrillic↔Latin person Parquets (`rmatch --external` vs `Splink 5.0` with DuckDB SQL transliteration & skew guard).
2. **[`eval_accuracy_and_perf.py`](eval_accuracy_and_perf.py)** — Synthetic dirty KZ/RU/Latin cross-script deduplication (`1k` / `10k` / `50k` rows), in-memory vs `--force-spill` vs `--external` parity check, and identical-CSV head-to-head vs DuckDB SQL (raw & SQL-transliterated).

## Run

```bash
cargo build --locked --release -p rmatch-cli -p rmatch-ffi -p rmatch-service

# Synthetic KZ/RU/Latin benchmark + parity + shared-CSV DuckDB baseline
python benchmarks/eval_accuracy_and_perf.py

# Multi-million-row external stress benchmark (2M / 5M / 10M)
./target/release/rmatch bench --external --records 10000000 --memory-budget-mb 1024 --queries 200

# Open-dataset 5-suite benchmark vs Splink 5.0 (DuckDB)
pip install splink==5.0.0 duckdb pyarrow pandas psutil
python benchmarks/eval_open_datasets.py --data-dir /tmp/er-datasets --download --suites 1,2,3,4,5
```

## Full Results & Methodology

See [`docs/benchmarks.md`](../docs/benchmarks.md) for the complete hardware/methodology breakdown and measured tables across all 5 open-dataset suites, `2M/5M/10M` external stress tests, `warm_hybrid` vs `warm` comparison, `--emit-rgraph` + `rgraph inspect --verify`, and `rmatchd` live HTTP throughput.
