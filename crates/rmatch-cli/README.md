# `rmatch-cli`

Standalone CLI (`rmatch`) for training, deduplicating (in-memory or `--external`), linking, indexing (`RMATCH01`), exporting (`RGRAPH01`), evaluating, matching, inspecting, explaining, reporting, and benchmarking entity resolution pipelines.

## Commands

| Command | Purpose |
|---|---|
| `rmatch train` | Estimate Fellegi-Sunter `m`/`u`/`lambda` parameters via unsupervised or semi-supervised (`--labels`) Multi-Pass conditional EM |
| `rmatch dedupe` | Deduplicate single files or multi-file/glob shards (`--external`, `--spill-dir`, `--threads`); emit clusters, pairs, Golden Records, `RMATCH01`, `RGRAPH01`, and/or HTML report |
| `rmatch link` | Link two datasets (`--left`, `--right`) strictly across distinct sources (`LinkMode::LinkOnly`) |
| `rmatch build-index` | Build a single-file `mmap` `RMATCH01` index (`--external` streaming writer with zero-copy POD TF) |
| `rmatch eval` | Compute exact `O(N)` Pairwise & B-cubed Precision / Recall / F1 against ground-truth clusters (`--json`) |
| `rmatch match` | Match a single JSON `--record` or stream JSONL queries from `--input` / stdin against an `RMATCH01` index (`--group-by-cluster`, `--warm-hybrid`) |
| `rmatch inspect` | Inspect `RMATCH01` header, blocking stats, and model summary (`--verify`, `--trusted-open`, `--json`) |
| `rmatch explain` | Print per-field Fellegi-Sunter Waterfall JSON for two indexed record keys or two inline JSON records |
| `rmatch report` | Render a self-contained air-gapped HTML report from an existing `RMATCH01` index |
| `rmatch bench` | Run reproducible synthetic KZ/RU/Lat accuracy, throughput, and `--external` multi-million-row scale benchmarks |

## Examples

```bash
# Billion-row-ready external-memory dedupe over sharded Parquet files
rmatch dedupe \
  --external \
  --input "data/shard_*.parquet" \
  --model model.toml \
  --memory-budget-mb 512 \
  --spill-dir /mnt/nvme/spill \
  --out-clusters out/clusters.parquet \
  --out-golden out/golden.parquet \
  --out-index out/entities.rmatch \
  --emit-rgraph out/entities.rgraph

# Semi-supervised EM training with labeled validation pairs (or --preset person_kz|person_global|company|product)
rmatch train --input data.parquet --model model.toml --labels pairs.csv --out trained.toml

# O(N) cluster evaluation against ground truth
rmatch eval --clusters out/clusters.parquet --truth truth.csv --json

# Streaming batch match from stdin JSONL
cat queries.jsonl | rmatch match --index out/entities.rmatch --warm-hybrid --group-by-cluster
```

## Documentation

[Model & CLI Reference](https://github.com/unbatch/rmatch/blob/main/docs/model-and-cli-reference.md) · [Benchmarks](https://github.com/unbatch/rmatch/blob/main/docs/benchmarks.md)

## License

Apache-2.0 ([LICENSE](LICENSE))
