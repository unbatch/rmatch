# `rmatch-io`

Streaming columnar ingest and export for `rmatch-core`: multi-file/glob Apache Parquet, Arrow `RecordBatch`, RFC-4180 CSV/TSV, and JSONL, supporting both in-memory `RecordTable` and disk-backed `ExternalRecordStore`.

## Installation

```toml
[dependencies]
rmatch-io = "0.1.0"
```

## Capabilities

- **Multi-file and glob expansion (`expand_input_paths`, `peek_union_schema_columns`, `ingest_paths_to_external`)**: expands comma-separated paths, directories, and multi-segment `*`/`?` glob patterns across heterogeneous CSV, TSV, JSONL, and Parquet shards, discovering the union column schema and streaming directly into `ExternalRecordStoreBuilder`.
- **Streaming CSV / TSV (`read_delimited_file`, `read_delimited_reader`)**: 64 KiB `BufReader` byte-level RFC-4180 state machine with UTF-8 BOM stripping, quoted fields, doubled `""` escapes, `\r\n`/`\n`/`\r` endings, embedded newlines, `MAX_CSV_ROW_BYTES` (`64 MiB`), `MAX_CSV_FIELDS` (`16,384`), and deterministic duplicate column disambiguation.
- **Streaming Parquet and Arrow (`read_parquet_file`, `append_record_batch`)**: reads 8,192-row Arrow `RecordBatch`es with zero-allocation UTF-8 fast paths (`StringArray`, `LargeStringArray`, `StringViewArray`), supporting integers, floats, booleans, `Date32`, `Date64`, `Timestamp*`, `Decimal128`, `Decimal256`, `List`/`LargeList`/`FixedSizeList`, and depth-bounded `DictionaryArray<*>`.
- **Streaming JSONL (`read_jsonl_file`)**: UTF-8 BOM stripping, `16 MiB` single-line cap, case-insensitive `rec_id` resolution, and empty `[]`/`{}` mapped to `""`.
- **Chunked ZSTD Parquet, CSV, TSV, and JSONL export (`write_clusters*`, `write_pairs*`, `write_golden_records*`)**: streams Parquet output in `65,536`-row ZSTD row groups from both in-memory and external-memory outputs, with consistent `attr_*` disambiguation when user attributes collide with Golden Record metadata columns (`cluster_id`, `member_count`, `confidence`, `member_keys`).

## Quick Example

```rust,no_run
use rmatch_io::{expand_input_paths, read_table};

fn main() -> std::io::Result<()> {
    let paths = expand_input_paths("shards/*.parquet")?;
    let table = read_table(&paths[0], "crm", Some("id"))?;
    println!("loaded {} rows, {} columns", table.len(), table.column_names().len());
    Ok(())
}
```

## Tests

```bash
cargo test --locked -p rmatch-io
```

## Documentation

[Architecture](https://github.com/unbatch/rmatch/blob/main/docs/architecture.md) · [Model & CLI Reference](https://github.com/unbatch/rmatch/blob/main/docs/model-and-cli-reference.md)
