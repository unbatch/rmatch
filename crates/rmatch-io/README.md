# rmatch-io

Streaming columnar ingest and export for `rmatch-core`: multi-file/glob Apache Parquet, Arrow `RecordBatch`, RFC-4180 CSV/TSV, and JSONL — supporting both in-memory `RecordTable` and billion-row disk-backed `ExternalRecordStore`.

## Capabilities

- **Multi-File & Glob Expansion (`expand_input_paths`, `peek_schema_columns`, `ingest_paths_to_external`)**: expands comma-separated paths, directories, and `*`/`?` glob patterns across heterogeneous CSV, TSV, JSONL, and Parquet files and streams rows directly into `ExternalRecordStoreBuilder` with zero full-table RAM requirement.
- **Streaming CSV / TSV (`read_delimited_file`, `read_delimited_reader`)**: 64 KiB `BufReader` byte-level RFC-4180 state machine with UTF-8 BOM stripping, quoted fields, doubled `""` escapes, `\r\n`/`\n`/`\r` line endings, embedded newlines, `MAX_CSV_ROW_BYTES` (`64 MiB`), `MAX_CSV_FIELDS` (`16,384`), and duplicate column disambiguation.
- **Streaming Parquet & Arrow (`read_parquet_file`, `append_record_batch`)**: reads 8,192-row Arrow `RecordBatch`es with zero-allocation UTF-8 fast paths (`StringArray`, `LargeStringArray`, `StringViewArray`), preserving integers, booleans, `Date32`, `Date64`, `Timestamp*`, and bounded-depth `DictionaryArray<*>` columns.
- **Streaming JSONL (`read_jsonl_file`)**: UTF-8 BOM stripping, bounded single-line cap (`16 MiB`), empty `[]`/`{}` mapped to `""`.
- **Chunked ZSTD Parquet / CSV / TSV / JSONL Export (`write_clusters*`, `write_pairs*`, `write_golden_records*`)**: streams Parquet outputs in `65,536`-row ZSTD-compressed row groups from both in-memory and external-memory (`ExternalClusterResult` / `ExternalScoredPairs` / `stream_golden_records`) outputs.

## Usage

```rust,no_run
use std::path::Path;
use rmatch_io::{expand_input_paths, read_table};

let paths = expand_input_paths("shards/*.parquet")?;
let table = read_table(&paths[0], "crm", Some("id"))?;
println!("loaded {} rows, {} columns", table.len(), table.column_names().len());
# Ok::<(), std::io::Error>(())
```

## License

Apache-2.0 ([LICENSE](LICENSE))
