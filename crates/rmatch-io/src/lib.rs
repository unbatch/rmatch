//! Columnar ingest and export for `rmatch`: Parquet, Arrow `RecordBatch`, CSV, TSV, and JSONL.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::array::{
    Array, BooleanArray, Date32Array, Date64Array, Decimal128Array, Decimal256Array, DictionaryArray,
    FixedSizeListArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, LargeListArray,
    LargeStringArray, ListArray, StringArray, StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_array::types::{Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use rmatch_core::cluster::{ClusterResult, GoldenRecord};
use rmatch_core::external::{
    ExternalClusterResult, ExternalRecordStore, ExternalRecordStoreBuilder, ExternalScoredPairs, stream_golden_records,
};
use rmatch_core::model::{ModelSpec, SurvivorshipStrategy};
use rmatch_core::scoring::ScoredPair;
use rmatch_core::storage::{ClusterId, RecordId, RecordTable, SourceId};

/// Supported input/output tabular file formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataFormat {
    Csv,
    Tsv,
    Jsonl,
    Parquet,
}

impl DataFormat {
    /// Detect format from file extension (defaults to CSV if unrecognized).
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
            Some("tsv" | "tab") => Self::Tsv,
            Some("jsonl" | "ndjson" | "json") => Self::Jsonl,
            Some("parquet" | "pq") => Self::Parquet,
            _ => Self::Csv,
        }
    }
}

/// Read a tabular file (Parquet, CSV, TSV, or JSONL) into a compact [`RecordTable`].
///
/// # Errors
///
/// Returns an I/O error if `path` cannot be opened or read, or [`ErrorKind::InvalidData`] if the
/// file cannot be parsed according to its detected format.
pub fn read_table(path: &Path, source_name: &str, id_column: Option<&str>) -> io::Result<RecordTable> {
    match DataFormat::from_path(path) {
        DataFormat::Csv => read_delimited_file(path, b',', source_name, id_column),
        DataFormat::Tsv => read_delimited_file(path, b'\t', source_name, id_column),
        DataFormat::Jsonl => read_jsonl_file(path, source_name, id_column),
        DataFormat::Parquet => read_parquet_file(path, source_name, id_column),
    }
}

/// Read a CSV or TSV file via streaming [`BufReader`] directly into a [`RecordTable`].
///
/// # Errors
///
/// Returns an I/O error if `path` cannot be opened or read, or [`ErrorKind::InvalidData`] on
/// malformed CSV/TSV syntax, invalid UTF-8, or rows exceeding [`MAX_CSV_ROW_BYTES`].
pub fn read_delimited_file(
    path: &Path,
    delimiter: u8,
    source_name: &str,
    id_column: Option<&str>,
) -> io::Result<RecordTable> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    read_delimited_reader(reader, delimiter, source_name, id_column)
}

/// Parse RFC-4180 CSV/TSV text into a [`RecordTable`].
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`] if `delimiter` is invalid, or [`ErrorKind::InvalidData`] on
/// empty/malformed CSV/TSV input or rows exceeding [`MAX_CSV_ROW_BYTES`].
pub fn read_delimited_str(
    input: &str,
    delimiter: u8,
    source_name: &str,
    id_column: Option<&str>,
) -> io::Result<RecordTable> {
    read_delimited_reader(input.as_bytes(), delimiter, source_name, id_column)
}

/// Default maximum bytes allowed for a single CSV/TSV logical row (64 MiB), preventing
/// unbounded memory growth on corrupt files with unclosed quotes.
pub const MAX_CSV_ROW_BYTES: usize = 64 * 1024 * 1024;
/// Maximum fields allowed in a single CSV/TSV row (prevents unbounded `field_ends` growth on delimiter floods).
pub const MAX_CSV_FIELDS: usize = 16_384;
/// Maximum bytes allowed for a single JSONL line (16 MiB).
pub const MAX_JSONL_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_PARQUET_PREALLOC_ROWS: usize = 1_000_000;
const PARQUET_ROW_GROUP_ROWS: usize = 65_536;
const MAX_ARROW_DICT_DEPTH: u8 = 8;

/// Stream RFC-4180 CSV/TSV rows from any [`BufRead`] source directly into a [`RecordTable`]
/// without materializing the full file or an intermediate `Vec<Vec<String>>`.
///
/// Handles UTF-8 BOM, quoted fields, doubled `""` quotes, `\r\n`/`\n`/`\r` line endings,
/// and embedded newlines inside quoted fields. Rejects unclosed quoted fields at EOF and
/// single rows exceeding [`MAX_CSV_ROW_BYTES`].
///
/// # Errors
///
/// Returns an I/O error if reading from `reader` fails, [`ErrorKind::InvalidInput`] for an invalid
/// delimiter, or [`ErrorKind::InvalidData`] on malformed CSV/TSV rows or invalid UTF-8.
pub fn read_delimited_reader<R: BufRead>(
    reader: R,
    delimiter: u8,
    source_name: &str,
    id_column: Option<&str>,
) -> io::Result<RecordTable> {
    read_delimited_reader_with_limit(reader, delimiter, source_name, id_column, MAX_CSV_ROW_BYTES)
}

fn read_delimited_reader_with_limit<R: BufRead>(
    reader: R,
    delimiter: u8,
    source_name: &str,
    id_column: Option<&str>,
    max_row_bytes: usize,
) -> io::Result<RecordTable> {
    if !delimiter.is_ascii() || matches!(delimiter, b'"' | b'\r' | b'\n') {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("invalid CSV/TSV delimiter byte: 0x{delimiter:02x}"),
        ));
    }
    let mut csv = CsvStreamReader::new(reader, delimiter, max_row_bytes);
    csv.strip_utf8_bom()?;

    let mut row_buf: Vec<u8> = Vec::with_capacity(256);
    let mut field_ends: Vec<usize> = Vec::with_capacity(16);

    if !csv.next_row(&mut row_buf, &mut field_ends)? {
        return Err(io::Error::new(ErrorKind::InvalidData, "empty CSV/TSV input"));
    }

    let mut columns: Vec<String> = Vec::with_capacity(field_ends.len());
    let mut start = 0usize;
    for &end in &field_ends {
        let field = std::str::from_utf8(&row_buf[start..end])
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 in CSV/TSV header: {e}")))?;
        columns.push(field.trim().to_string());
        start = end;
    }
    if columns.is_empty() || columns.iter().all(String::is_empty) {
        return Err(io::Error::new(ErrorKind::InvalidData, "CSV header has no columns"));
    }
    disambiguate_column_names(&mut columns);

    let id_col_idx = resolve_id_col_idx(&columns, id_column);
    let mut table = RecordTable::new(columns.clone());
    let src = table.intern_source(source_name);

    let col_count = columns.len();
    let mut r_idx: usize = 0;

    while csv.next_row(&mut row_buf, &mut field_ends)? {
        let cur_idx = r_idx;
        r_idx += 1;

        if field_ends.is_empty() {
            continue;
        }
        if field_ends.len() == 1 {
            let only = std::str::from_utf8(&row_buf[..field_ends[0]]).map_err(|e| {
                io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 in CSV/TSV row {}: {e}", cur_idx + 2))
            })?;
            if only.trim().is_empty() {
                continue;
            }
        }

        let mut stack_refs: [&str; 32] = [""; 32];
        let mut heap_refs: Vec<&str> = Vec::new();
        let row_refs: &mut [&str] = if col_count <= stack_refs.len() {
            &mut stack_refs[..col_count]
        } else {
            heap_refs.resize(col_count, "");
            heap_refs.as_mut_slice()
        };

        let mut field_start = 0usize;
        for (c, &field_end) in field_ends.iter().enumerate() {
            let field = std::str::from_utf8(&row_buf[field_start..field_end]).map_err(|e| {
                io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 in CSV/TSV row {}: {e}", cur_idx + 2))
            })?;
            if c < col_count {
                row_refs[c] = field;
            }
            field_start = field_end;
        }

        let key: Cow<'_, str> = id_col_idx
            .and_then(|i| row_refs.get(i).copied())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| Cow::Owned(format!("{source_name}_{cur_idx}")), Cow::Borrowed);
        table.push_row(&key, src, row_refs);
    }
    Ok(table)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CsvState {
    FieldStart,
    InUnquoted,
    InQuotes,
    QuoteInQuotes,
    AfterCr,
}

struct CsvStreamReader<R> {
    reader: R,
    delimiter: u8,
    max_row_bytes: usize,
    state: CsvState,
    pending: [u8; 3],
    pending_pos: usize,
    pending_len: usize,
    eof: bool,
}

impl<R: BufRead> CsvStreamReader<R> {
    const fn new(reader: R, delimiter: u8, max_row_bytes: usize) -> Self {
        Self {
            reader,
            delimiter,
            max_row_bytes,
            state: CsvState::FieldStart,
            pending: [0; 3],
            pending_pos: 0,
            pending_len: 0,
            eof: false,
        }
    }

    fn push_byte(row_buf: &mut Vec<u8>, b: u8, max_row_bytes: usize) -> io::Result<()> {
        if row_buf.len() >= max_row_bytes {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("CSV/TSV row exceeds maximum size of {max_row_bytes} bytes"),
            ));
        }
        row_buf.push(b);
        Ok(())
    }

    fn push_field_end(field_ends: &mut Vec<usize>, end: usize) -> io::Result<()> {
        if field_ends.len() >= MAX_CSV_FIELDS {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("CSV/TSV row exceeds maximum field count of {MAX_CSV_FIELDS}"),
            ));
        }
        field_ends.push(end);
        Ok(())
    }

    fn strip_utf8_bom(&mut self) -> io::Result<()> {
        let mut probe = [0u8; 3];
        let mut n = 0usize;
        while n < 3 {
            let buf = match self.reader.fill_buf() {
                Ok(b) => b,
                Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if buf.is_empty() {
                break;
            }
            let b = buf[0];
            if n == 0 && b != 0xEF {
                return Ok(());
            }
            self.reader.consume(1);
            probe[n] = b;
            n += 1;
            if n == 2 && probe[1] != 0xBB {
                break;
            }
            if n == 3 && probe[2] == 0xBF {
                return Ok(());
            }
        }
        self.pending[..n].copy_from_slice(&probe[..n]);
        self.pending_pos = 0;
        self.pending_len = n;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "RFC-4180 streaming CSV state machine is clearer as one transition table"
    )]
    fn next_row(&mut self, row_buf: &mut Vec<u8>, field_ends: &mut Vec<usize>) -> io::Result<bool> {
        row_buf.clear();
        field_ends.clear();
        if self.eof {
            return Ok(false);
        }

        loop {
            let from_pending = self.pending_pos < self.pending_len;
            let pending_copy = self.pending;
            let buf: &[u8] = if from_pending {
                &pending_copy[self.pending_pos..self.pending_len]
            } else {
                match self.reader.fill_buf() {
                    Ok(b) => b,
                    Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            };

            if buf.is_empty() {
                self.eof = true;
                return match self.state {
                    CsvState::FieldStart => {
                        if field_ends.is_empty() {
                            Ok(false)
                        } else {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            Ok(true)
                        }
                    }
                    CsvState::InUnquoted | CsvState::QuoteInQuotes => {
                        Self::push_field_end(field_ends, row_buf.len())?;
                        self.state = CsvState::FieldStart;
                        Ok(true)
                    }
                    CsvState::InQuotes => {
                        self.state = CsvState::FieldStart;
                        Err(io::Error::new(ErrorKind::InvalidData, "unclosed quoted field in CSV/TSV input"))
                    }
                    CsvState::AfterCr => {
                        self.state = CsvState::FieldStart;
                        Ok(false)
                    }
                };
            }

            let max_row_bytes = self.max_row_bytes;
            let mut consumed = 0usize;
            let mut row_done = false;
            while consumed < buf.len() {
                let b = buf[consumed];
                match self.state {
                    CsvState::AfterCr => {
                        self.state = CsvState::FieldStart;
                        if b == b'\n' {
                            consumed += 1;
                        }
                    }
                    CsvState::FieldStart => {
                        consumed += 1;
                        if b == b'"' {
                            self.state = CsvState::InQuotes;
                        } else if b == self.delimiter {
                            Self::push_field_end(field_ends, row_buf.len())?;
                        } else if b == b'\r' {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            self.state = CsvState::AfterCr;
                            row_done = true;
                            break;
                        } else if b == b'\n' {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            row_done = true;
                            break;
                        } else {
                            Self::push_byte(row_buf, b, max_row_bytes)?;
                            self.state = CsvState::InUnquoted;
                        }
                    }
                    CsvState::InUnquoted => {
                        consumed += 1;
                        if b == self.delimiter {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            self.state = CsvState::FieldStart;
                        } else if b == b'\r' {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            self.state = CsvState::AfterCr;
                            row_done = true;
                            break;
                        } else if b == b'\n' {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            self.state = CsvState::FieldStart;
                            row_done = true;
                            break;
                        } else {
                            Self::push_byte(row_buf, b, max_row_bytes)?;
                        }
                    }
                    CsvState::InQuotes => {
                        consumed += 1;
                        if b == b'"' {
                            self.state = CsvState::QuoteInQuotes;
                        } else {
                            Self::push_byte(row_buf, b, max_row_bytes)?;
                        }
                    }
                    CsvState::QuoteInQuotes => {
                        consumed += 1;
                        if b == b'"' {
                            Self::push_byte(row_buf, b'"', max_row_bytes)?;
                            self.state = CsvState::InQuotes;
                        } else if b == self.delimiter {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            self.state = CsvState::FieldStart;
                        } else if b == b'\r' {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            self.state = CsvState::AfterCr;
                            row_done = true;
                            break;
                        } else if b == b'\n' {
                            Self::push_field_end(field_ends, row_buf.len())?;
                            self.state = CsvState::FieldStart;
                            row_done = true;
                            break;
                        } else {
                            Self::push_byte(row_buf, b, max_row_bytes)?;
                            self.state = CsvState::InUnquoted;
                        }
                    }
                }
            }

            if from_pending {
                self.pending_pos += consumed;
            } else {
                self.reader.consume(consumed);
            }
            if row_done {
                return Ok(true);
            }
        }
    }
}

/// Read a newline-delimited JSON (JSONL) file into a [`RecordTable`] with bounded line size and UTF-8 BOM stripping.
///
/// # Errors
///
/// Returns an I/O error if `path` cannot be opened or read, or [`ErrorKind::InvalidData`] if a line
/// exceeds [`MAX_JSONL_LINE_BYTES`], contains invalid UTF-8, or is not a valid JSON object.
pub fn read_jsonl_file(path: &Path, source_name: &str, id_column: Option<&str>) -> io::Result<RecordTable> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    read_jsonl_reader_with_limit(reader, source_name, id_column, MAX_JSONL_LINE_BYTES)
}

fn read_jsonl_reader_with_limit<R: BufRead>(
    mut reader: R,
    source_name: &str,
    id_column: Option<&str>,
    max_line_bytes: usize,
) -> io::Result<RecordTable> {
    let mut table = RecordTable::new(Vec::new());
    let src = table.intern_source(source_name);
    let mut line_buf: Vec<u8> = Vec::with_capacity(1024);
    let mut line_no: usize = 0;

    while read_bounded_line(&mut reader, &mut line_buf, max_line_bytes)? {
        let cur_line = line_no;
        line_no += 1;
        let line_str = std::str::from_utf8(&line_buf).map_err(|e| {
            io::Error::new(ErrorKind::InvalidData, format!("JSONL line {}: invalid UTF-8: {e}", cur_line + 1))
        })?;
        let cleaned = if cur_line == 0 { line_str.strip_prefix('\u{feff}').unwrap_or(line_str) } else { line_str };
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("JSONL line {}: {e}", cur_line + 1)))?;
        let Some(obj) = val.as_object() else {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("JSONL line {}: expected JSON object", cur_line + 1),
            ));
        };
        let mut map = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            let s = json_value_to_string(v).into_owned();
            map.insert(k.clone(), s);
        }
        let key: Cow<'_, str> = resolve_json_map_id(&map, id_column)
            .map_or_else(|| Cow::Owned(format!("{source_name}_{cur_line}")), Cow::Borrowed);
        table.push_map(&key, src, &map, true);
    }
    Ok(table)
}

fn read_bounded_line<R: BufRead>(reader: &mut R, out: &mut Vec<u8>, max_bytes: usize) -> io::Result<bool> {
    out.clear();
    loop {
        let buf = match reader.fill_buf() {
            Ok(b) => b,
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if buf.is_empty() {
            return Ok(!out.is_empty());
        }
        if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            if out.len() + nl > max_bytes {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("JSONL line exceeds maximum size of {max_bytes} bytes"),
                ));
            }
            out.extend_from_slice(&buf[..nl]);
            reader.consume(nl + 1);
            return Ok(true);
        }
        if out.len() + buf.len() > max_bytes {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("JSONL line exceeds maximum size of {max_bytes} bytes"),
            ));
        }
        out.extend_from_slice(buf);
        let n = buf.len();
        reader.consume(n);
    }
}

/// Read an Apache Parquet file via streaming Arrow `RecordBatch`es into a [`RecordTable`].
///
/// # Errors
///
/// Returns an I/O error if `path` cannot be opened, or [`ErrorKind::InvalidData`] if the Parquet
/// metadata or batches fail to decode.
pub fn read_parquet_file(path: &Path, source_name: &str, id_column: Option<&str>) -> io::Result<RecordTable> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("{}: {e}", path.display())))?;
    let mut col_names: Vec<String> = builder.schema().fields().iter().map(|f| f.name().clone()).collect();
    disambiguate_column_names(&mut col_names);
    let expected_rows =
        usize::try_from(builder.metadata().file_metadata().num_rows()).unwrap_or(0).min(MAX_PARQUET_PREALLOC_ROWS);
    let reader = builder
        .with_batch_size(8192)
        .build()
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("{}: {e}", path.display())))?;

    let mut table = RecordTable::with_capacity(col_names, expected_rows);
    let src = table.intern_source(source_name);
    for batch_res in reader {
        let batch = batch_res.map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
        append_record_batch(&mut table, &batch, src, source_name, id_column)?;
    }
    Ok(table)
}

/// Append an Arrow [`RecordBatch`] into a [`RecordTable`] without intermediate JSON/Python conversions.
///
/// # Errors
///
/// Returns an I/O error if appending rows fails (currently infallible for in-memory tables).
pub fn append_record_batch(
    table: &mut RecordTable,
    batch: &RecordBatch,
    src: rmatch_core::storage::SourceId,
    source_name: &str,
    id_column: Option<&str>,
) -> io::Result<()> {
    let schema = batch.schema();
    let n_rows = batch.num_rows();
    let n_cols = batch.num_columns();
    if n_rows == 0 || n_cols == 0 {
        return Ok(());
    }

    let mut batch_col_names: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
    disambiguate_column_names(&mut batch_col_names);
    let mut table_col_indices = Vec::with_capacity(n_cols);
    for name in &batch_col_names {
        table_col_indices.push(table.ensure_column(name));
    }
    let id_batch_idx = resolve_id_col_idx(&batch_col_names, id_column);
    let total_cols = table.column_names().len();
    let mut scratch: Vec<Cow<'_, str>> = vec![Cow::Borrowed(""); total_cols];
    let base_idx = table.len();

    // Fast downcast cache per column so UTF-8 Arrow columns avoid per-cell String allocations completely.
    let utf8_cols: Vec<Option<&StringArray>> =
        (0..n_cols).map(|c| batch.column(c).as_any().downcast_ref::<StringArray>()).collect();
    let large_utf8_cols: Vec<Option<&LargeStringArray>> =
        (0..n_cols).map(|c| batch.column(c).as_any().downcast_ref::<LargeStringArray>()).collect();
    let view_utf8_cols: Vec<Option<&StringViewArray>> =
        (0..n_cols).map(|c| batch.column(c).as_any().downcast_ref::<StringViewArray>()).collect();

    ingest_arrow_vector_columns(table, batch, &batch_col_names, base_idx, n_rows);

    for r in 0..n_rows {
        // Populate Cow scratch only for non-UTF8 columns (Dictionary/Bool still borrow zero-copy!)
        for (c, &t_idx) in table_col_indices.iter().enumerate() {
            if utf8_cols[c].is_none() && large_utf8_cols[c].is_none() && view_utf8_cols[c].is_none() {
                scratch[t_idx] = arrow_value_to_string(batch.column(c).as_ref(), r);
            }
        }
        let mut stack_refs: [&str; 32] = [""; 32];
        let mut heap_refs: Vec<&str> = Vec::new();
        let refs: &mut [&str] = if total_cols <= stack_refs.len() {
            &mut stack_refs[..total_cols]
        } else {
            heap_refs.resize(total_cols, "");
            heap_refs.as_mut_slice()
        };
        for (c, &t_idx) in table_col_indices.iter().enumerate() {
            if let Some(a) = utf8_cols[c] {
                if !a.is_null(r) {
                    refs[t_idx] = a.value(r);
                }
            } else if let Some(a) = large_utf8_cols[c] {
                if !a.is_null(r) {
                    refs[t_idx] = a.value(r);
                }
            } else if let Some(a) = view_utf8_cols[c] {
                if !a.is_null(r) {
                    refs[t_idx] = a.value(r);
                }
            } else {
                refs[t_idx] = scratch[t_idx].as_ref();
            }
        }
        let key_opt = id_batch_idx.map(|bi| refs[table_col_indices[bi]].trim()).filter(|s| !s.is_empty());
        if let Some(key) = key_opt {
            table.push_row(key, src, refs);
        } else {
            let fallback = format!("{source_name}_{}", base_idx + r);
            table.push_row(&fallback, src, refs);
        }
    }
    Ok(())
}

fn ingest_arrow_vector_columns(
    table: &mut RecordTable,
    batch: &RecordBatch,
    batch_col_names: &[String],
    base_idx: usize,
    n_rows: usize,
) {
    for (c, col_name) in batch_col_names.iter().enumerate() {
        let Some(fsl) = batch.column(c).as_any().downcast_ref::<FixedSizeListArray>() else {
            continue;
        };
        if !matches!(fsl.value_type(), DataType::Float32 | DataType::Float64) {
            continue;
        }
        let dim = usize::try_from(fsl.value_length()).unwrap_or(0);
        if dim == 0 || dim > rmatch_core::vector::MAX_VECTOR_DIM {
            continue;
        }
        let mut vcol = table.vector_column(col_name).cloned().unwrap_or_else(|| {
            let mut vc =
                rmatch_core::vector::VectorColumn::try_with_capacity(dim, base_idx + n_rows).unwrap_or_default();
            for _ in 0..base_idx {
                vc.push_slice(None);
            }
            vc
        });
        for r in 0..n_rows {
            if fsl.is_null(r) {
                vcol.push_slice(None);
                continue;
            }
            let arr = fsl.value(r);
            if let Some(f32_arr) = arr.as_any().downcast_ref::<Float32Array>() {
                if f32_arr.null_count() == 0 {
                    vcol.push_slice(Some(f32_arr.values()));
                } else {
                    vcol.push_slice(None);
                }
            } else if let Some(f64_arr) = arr.as_any().downcast_ref::<Float64Array>() {
                if f64_arr.null_count() == 0 {
                    vcol.push_f64_slice(Some(f64_arr.values()));
                } else {
                    vcol.push_slice(None);
                }
            } else {
                vcol.push_slice(None);
            }
        }
        table.set_vector_column(col_name.clone(), vcol);
    }
}

/// Write incremental cluster delta reconciliation events (`NEW`, `UNCHANGED`, `MERGE`, `SPLIT`)
/// to JSONL or Parquet format (auto-detected from `path` extension).
///
/// # Errors
///
/// Returns an I/O error if parent directories or the file cannot be created/written, or
/// [`ErrorKind::InvalidData`] if serialization/Parquet encoding fails.
pub fn write_delta_events(path: &Path, events: &[rmatch_core::delta::DeltaEvent]) -> io::Result<()> {
    ensure_parent_dir(path)?;
    match DataFormat::from_path(path) {
        DataFormat::Parquet => {
            let kinds: Vec<&str> = events
                .iter()
                .map(|e| match e.kind {
                    rmatch_core::delta::DeltaEventKind::New => "NEW",
                    rmatch_core::delta::DeltaEventKind::Unchanged => "UNCHANGED",
                    rmatch_core::delta::DeltaEventKind::Merge => "MERGE",
                    rmatch_core::delta::DeltaEventKind::Split => "SPLIT",
                })
                .collect();
            let entity_ids: Vec<u64> = events.iter().map(|e| e.entity_id).collect();
            let cluster_ids: Vec<Option<u32>> = events.iter().map(|e| e.cluster_id).collect();
            let prev_ids_json: Vec<String> = events
                .iter()
                .map(|e| serde_json::to_string(&e.previous_entity_ids).unwrap_or_else(|_| "[]".to_string()))
                .collect();
            let res_ids_json: Vec<String> = events
                .iter()
                .map(|e| serde_json::to_string(&e.resulting_entity_ids).unwrap_or_else(|_| "[]".to_string()))
                .collect();
            let member_counts: Vec<u32> = events.iter().map(|e| e.member_count).collect();
            let added_counts: Vec<u32> = events.iter().map(|e| e.added_members).collect();
            let removed_counts: Vec<u32> = events.iter().map(|e| e.removed_members).collect();

            let schema = Arc::new(Schema::new(vec![
                Field::new("event", DataType::Utf8, false),
                Field::new("entity_id", DataType::UInt64, false),
                Field::new("cluster_id", DataType::UInt32, true),
                Field::new("previous_entity_ids", DataType::Utf8, false),
                Field::new("resulting_entity_ids", DataType::Utf8, false),
                Field::new("member_count", DataType::UInt32, false),
                Field::new("added_members", DataType::UInt32, false),
                Field::new("removed_members", DataType::UInt32, false),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(kinds)),
                    Arc::new(UInt64Array::from(entity_ids)),
                    Arc::new(UInt32Array::from(cluster_ids)),
                    Arc::new(StringArray::from(prev_ids_json)),
                    Arc::new(StringArray::from(res_ids_json)),
                    Arc::new(UInt32Array::from(member_counts)),
                    Arc::new(UInt32Array::from(added_counts)),
                    Arc::new(UInt32Array::from(removed_counts)),
                ],
            )
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("delta parquet batch: {e}")))?;

            let props = WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::default())).build();
            let file = File::create(path)?;
            let mut writer = ArrowWriter::try_new(file, schema, Some(props))
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("delta parquet writer: {e}")))?;
            writer
                .write(&batch)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("delta parquet write: {e}")))?;
            writer.close().map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("delta parquet close: {e}")))?;
            Ok(())
        }
        DataFormat::Jsonl | DataFormat::Csv | DataFormat::Tsv => {
            let mut w = BufWriter::new(File::create(path)?);
            rmatch_core::delta::write_delta_events_jsonl(events, &mut w)?;
            w.flush()
        }
    }
}

/// Write cluster assignments (`record_id,record_key,source,cluster_id,cluster_size,cluster_confidence`)
/// in CSV, JSONL, or Parquet format.
///
/// # Errors
///
/// Returns an I/O error if parent directories or the output file cannot be created/written, or
/// [`ErrorKind::InvalidData`] if Parquet batch encoding fails.
#[expect(
    clippy::cast_possible_truncation,
    reason = "RecordTable row indices and cluster sizes are bounded by u32 RecordId capacity"
)]
pub fn write_clusters(path: &Path, table: &RecordTable, clusters: &ClusterResult) -> io::Result<()> {
    ensure_parent_dir(path)?;
    match DataFormat::from_path(path) {
        DataFormat::Csv | DataFormat::Tsv => {
            let delim = if DataFormat::from_path(path) == DataFormat::Tsv { '\t' } else { ',' };
            let mut w = BufWriter::new(File::create(path)?);
            writeln!(
                w,
                "record_id{delim}record_key{delim}source{delim}cluster_id{delim}cluster_size{delim}cluster_confidence"
            )?;
            for r in 0..table.len() {
                let rid = RecordId(r as u32);
                let cid = clusters.record_to_cluster[r];
                let c_sz = clusters.members_of(cid).len();
                let conf = clusters.cluster_confidence[cid.as_usize()];
                writeln!(
                    w,
                    "{r}{d}{}{d}{}{d}{}{d}{c_sz}{d}{conf:.6}",
                    csv_escape(table.record_key(rid), delim),
                    csv_escape(table.source_name(table.source_id(rid)), delim),
                    cid.0,
                    d = delim
                )?;
            }
            w.flush()
        }
        DataFormat::Jsonl => {
            let mut w = BufWriter::new(File::create(path)?);
            for r in 0..table.len() {
                let rid = RecordId(r as u32);
                let cid = clusters.record_to_cluster[r];
                let obj = serde_json::json!({
                    "record_id": r as u32,
                    "record_key": table.record_key(rid),
                    "source": table.source_name(table.source_id(rid)),
                    "cluster_id": cid.0,
                    "cluster_size": clusters.members_of(cid).len(),
                    "cluster_confidence": clusters.cluster_confidence[cid.as_usize()],
                });
                writeln!(w, "{obj}")?;
            }
            w.flush()
        }
        DataFormat::Parquet => {
            let n = table.len();
            let schema = Arc::new(Schema::new(vec![
                Field::new("record_id", DataType::UInt32, false),
                Field::new("record_key", DataType::Utf8, false),
                Field::new("source", DataType::Utf8, false),
                Field::new("cluster_id", DataType::UInt32, false),
                Field::new("cluster_size", DataType::UInt32, false),
                Field::new("cluster_confidence", DataType::Float32, false),
            ]));
            let mut writer = create_parquet_writer(path, Arc::clone(&schema))?;
            let mut start = 0usize;
            while start < n {
                let end = (start + PARQUET_ROW_GROUP_ROWS).min(n);
                let rec_ids: Vec<u32> = (start as u32..end as u32).collect();
                let rec_keys: Vec<&str> = (start..end).map(|r| table.record_key(RecordId(r as u32))).collect();
                let sources: Vec<&str> =
                    (start..end).map(|r| table.source_name(table.source_id(RecordId(r as u32)))).collect();
                let cids: Vec<u32> = clusters.record_to_cluster[start..end].iter().map(|c| c.0).collect();
                let csizes: Vec<u32> = clusters.record_to_cluster[start..end]
                    .iter()
                    .map(|&c| clusters.members_of(c).len() as u32)
                    .collect();
                let confs: Vec<f32> = clusters.record_to_cluster[start..end]
                    .iter()
                    .map(|&c| clusters.cluster_confidence[c.as_usize()])
                    .collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(UInt32Array::from(rec_ids)),
                        Arc::new(StringArray::from(rec_keys)),
                        Arc::new(StringArray::from(sources)),
                        Arc::new(UInt32Array::from(cids)),
                        Arc::new(UInt32Array::from(csizes)),
                        Arc::new(Float32Array::from(confs)),
                    ],
                )
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                writer.write(&batch).map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                start = end;
            }
            writer.close().map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            Ok(())
        }
    }
}

/// Write scored candidate pairs in CSV, JSONL, or Parquet format.
///
/// # Errors
///
/// Returns an I/O error if the output file cannot be created or written, or
/// [`ErrorKind::InvalidData`] if Parquet batch encoding fails.
pub fn write_pairs(path: &Path, table: &RecordTable, pairs: &[ScoredPair]) -> io::Result<()> {
    ensure_parent_dir(path)?;
    match DataFormat::from_path(path) {
        DataFormat::Csv | DataFormat::Tsv => {
            let delim = if DataFormat::from_path(path) == DataFormat::Tsv { '\t' } else { ',' };
            let mut w = BufWriter::new(File::create(path)?);
            writeln!(
                w,
                "left_id{delim}right_id{delim}left_key{delim}right_key{delim}match_weight{delim}match_probability{delim}vetoed",
            )?;
            for p in pairs {
                writeln!(
                    w,
                    "{}{d}{}{d}{}{d}{}{d}{:.4}{d}{:.6}{d}{}",
                    p.left.0,
                    p.right.0,
                    csv_escape(table.record_key(p.left), delim),
                    csv_escape(table.record_key(p.right), delim),
                    p.weight,
                    p.probability,
                    p.vetoed,
                    d = delim,
                )?;
            }
            w.flush()
        }
        DataFormat::Jsonl => {
            let mut w = BufWriter::new(File::create(path)?);
            for p in pairs {
                let obj = serde_json::json!({
                    "left_id": p.left.0,
                    "right_id": p.right.0,
                    "left_key": table.record_key(p.left),
                    "right_key": table.record_key(p.right),
                    "match_weight": p.weight,
                    "match_probability": p.probability,
                    "vetoed": p.vetoed,
                });
                writeln!(w, "{obj}")?;
            }
            w.flush()
        }
        DataFormat::Parquet => {
            let schema = Arc::new(Schema::new(vec![
                Field::new("left_id", DataType::UInt32, false),
                Field::new("right_id", DataType::UInt32, false),
                Field::new("left_key", DataType::Utf8, false),
                Field::new("right_key", DataType::Utf8, false),
                Field::new("match_weight", DataType::Float32, false),
                Field::new("match_probability", DataType::Float32, false),
                Field::new("vetoed", DataType::Boolean, false),
            ]));
            let mut writer = create_parquet_writer(path, Arc::clone(&schema))?;
            for chunk in pairs.chunks(PARQUET_ROW_GROUP_ROWS) {
                let left_ids: Vec<u32> = chunk.iter().map(|p| p.left.0).collect();
                let right_ids: Vec<u32> = chunk.iter().map(|p| p.right.0).collect();
                let left_keys: Vec<&str> = chunk.iter().map(|p| table.record_key(p.left)).collect();
                let right_keys: Vec<&str> = chunk.iter().map(|p| table.record_key(p.right)).collect();
                let weights: Vec<f32> = chunk.iter().map(|p| p.weight).collect();
                let probs: Vec<f32> = chunk.iter().map(|p| p.probability).collect();
                let vetoes: Vec<bool> = chunk.iter().map(|p| p.vetoed).collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(UInt32Array::from(left_ids)),
                        Arc::new(UInt32Array::from(right_ids)),
                        Arc::new(StringArray::from(left_keys)),
                        Arc::new(StringArray::from(right_keys)),
                        Arc::new(Float32Array::from(weights)),
                        Arc::new(Float32Array::from(probs)),
                        Arc::new(BooleanArray::from(vetoes)),
                    ],
                )
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                writer.write(&batch).map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            }
            writer.close().map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            Ok(())
        }
    }
}

/// Write Golden Records in CSV, JSONL, or Parquet format.
///
/// # Errors
///
/// Returns an I/O error if the output file cannot be created or written, or
/// [`ErrorKind::InvalidData`] if JSON or Parquet serialization fails.
pub fn write_golden_records(path: &Path, columns: &[String], golden: &[GoldenRecord]) -> io::Result<()> {
    ensure_parent_dir(path)?;
    match DataFormat::from_path(path) {
        DataFormat::Csv | DataFormat::Tsv => {
            let delim = if DataFormat::from_path(path) == DataFormat::Tsv { '\t' } else { ',' };
            let out_col_names = disambiguate_golden_columns(columns);
            let mut w = BufWriter::new(File::create(path)?);
            write!(w, "cluster_id{delim}member_count{delim}confidence")?;
            for c in &out_col_names {
                write!(w, "{delim}{}", csv_escape(c, delim))?;
            }
            writeln!(w)?;
            for g in golden {
                write!(w, "{}{d}{}{d}{:.6}", g.cluster_id, g.member_count, g.confidence, d = delim)?;
                for c in columns {
                    let val = g.fields.get(c).map_or("", String::as_str);
                    write!(w, "{delim}{}", csv_escape(val, delim))?;
                }
                writeln!(w)?;
            }
            w.flush()
        }
        DataFormat::Jsonl => {
            let mut w = BufWriter::new(File::create(path)?);
            for g in golden {
                let line = serde_json::to_string(g).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
                writeln!(w, "{line}")?;
            }
            w.flush()
        }
        DataFormat::Parquet => {
            let out_col_names = disambiguate_golden_columns(columns);
            let mut fields = vec![
                Field::new("cluster_id", DataType::UInt32, false),
                Field::new("member_count", DataType::UInt32, false),
                Field::new("confidence", DataType::Float32, false),
            ];
            for out_name in &out_col_names {
                fields.push(Field::new(out_name, DataType::Utf8, false));
            }
            let schema = Arc::new(Schema::new(fields));
            let mut writer = create_parquet_writer(path, Arc::clone(&schema))?;
            for chunk in golden.chunks(PARQUET_ROW_GROUP_ROWS) {
                let mut arrays: Vec<Arc<dyn Array>> = vec![
                    Arc::new(UInt32Array::from(chunk.iter().map(|g| g.cluster_id).collect::<Vec<_>>())),
                    Arc::new(UInt32Array::from(
                        chunk.iter().map(|g| u32::try_from(g.member_count).unwrap_or(u32::MAX)).collect::<Vec<_>>(),
                    )),
                    Arc::new(Float32Array::from(chunk.iter().map(|g| g.confidence).collect::<Vec<_>>())),
                ];
                for col in columns {
                    let vals: Vec<&str> = chunk.iter().map(|g| g.fields.get(col).map_or("", String::as_str)).collect();
                    arrays.push(Arc::new(StringArray::from(vals)));
                }
                let batch = RecordBatch::try_new(Arc::clone(&schema), arrays)
                    .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                writer.write(&batch).map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            }
            writer.close().map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            Ok(())
        }
    }
}

/// Expand a single path, comma-separated path list, directory, or glob wildcard (`*`, `?`) into a sorted list of files.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`] if `spec` yields no paths, [`ErrorKind::NotFound`] if a
/// file, directory, or glob matches nothing, or an I/O error if directory traversal fails.
pub fn expand_input_paths(spec: &str) -> io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for raw_part in spec.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        if part.contains('*') || part.contains('?') {
            let mut matched = expand_glob_path(part)?;
            matched.sort();
            if matched.is_empty() {
                return Err(io::Error::new(ErrorKind::NotFound, format!("glob pattern '{part}' matched no files")));
            }
            out.extend(matched);
        } else {
            let p = PathBuf::from(part);
            if p.is_dir() {
                let mut files = Vec::new();
                for entry in fs::read_dir(&p)? {
                    let entry = entry?;
                    let path = entry.path();
                    if path.is_file() {
                        let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
                        if matches!(ext.as_deref(), Some("parquet" | "pq" | "csv" | "tsv" | "tab" | "jsonl" | "ndjson"))
                        {
                            files.push(path);
                        }
                    }
                }
                files.sort();
                if files.is_empty() {
                    return Err(io::Error::new(
                        ErrorKind::NotFound,
                        format!("directory '{}' contains no supported data files", p.display()),
                    ));
                }
                out.extend(files);
            } else if p.exists() {
                out.push(p);
            } else {
                return Err(io::Error::new(ErrorKind::NotFound, format!("input path '{}' not found", p.display())));
            }
        }
    }
    if out.is_empty() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "no input files specified"));
    }
    Ok(out)
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pat_idx, mut star_txt_idx) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pat_idx = Some(pi);
            pi += 1;
            star_txt_idx = ti;
        } else if let Some(sp) = star_pat_idx {
            pi = sp + 1;
            star_txt_idx += 1;
            ti = star_txt_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn expand_glob_path(pattern: &str) -> io::Result<Vec<PathBuf>> {
    use std::path::Component;
    let p = Path::new(pattern);
    let mut base_components: Vec<Component<'_>> = Vec::new();
    let mut rest: Vec<String> = Vec::new();
    let mut in_glob = false;
    for comp in p.components() {
        if in_glob {
            let s = comp.as_os_str().to_str().ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidInput, format!("invalid UTF-8 glob segment in '{pattern}'"))
            })?;
            rest.push(s.to_string());
        } else {
            let s = comp.as_os_str().to_str().unwrap_or("");
            if s.contains('*') || s.contains('?') {
                in_glob = true;
                rest.push(s.to_string());
            } else {
                base_components.push(comp);
            }
        }
    }
    let base: PathBuf =
        if base_components.is_empty() { PathBuf::from(".") } else { base_components.into_iter().collect() };
    let mut current = vec![base];
    for (idx, seg) in rest.iter().enumerate() {
        let is_last = idx + 1 == rest.len();
        let has_wild = seg.contains('*') || seg.contains('?');
        let mut next = Vec::new();
        for dir in current {
            if !has_wild {
                let cand = dir.join(seg);
                if (is_last && cand.is_file()) || (!is_last && cand.is_dir()) {
                    next.push(cand);
                }
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries {
                let entry = entry?;
                let path = entry.path();
                let keep = if is_last { path.is_file() } else { path.is_dir() };
                if keep
                    && let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && wildcard_match(seg, name)
                {
                    next.push(path);
                }
            }
        }
        current = next;
        if current.is_empty() {
            break;
        }
    }
    Ok(current)
}

/// Peek column names from a Parquet, CSV/TSV, or JSONL file without reading the full file.
///
/// # Errors
///
/// Returns an I/O error if `path` cannot be opened or read, or [`ErrorKind::InvalidData`] if the
/// file is empty, contains invalid UTF-8, or has a malformed header/JSONL payload.
pub fn peek_schema_columns(path: &Path) -> io::Result<Vec<String>> {
    match DataFormat::from_path(path) {
        DataFormat::Parquet => {
            let file = File::open(path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("{}: {e}", path.display())))?;
            let mut cols: Vec<String> = builder.schema().fields().iter().map(|f| f.name().clone()).collect();
            disambiguate_column_names(&mut cols);
            Ok(cols)
        }
        DataFormat::Csv | DataFormat::Tsv => {
            let delim = if DataFormat::from_path(path) == DataFormat::Tsv { b'\t' } else { b',' };
            let file = File::open(path)?;
            let mut csv = CsvStreamReader::new(BufReader::with_capacity(16 * 1024, file), delim, MAX_CSV_ROW_BYTES);
            csv.strip_utf8_bom()?;
            let mut row_buf = Vec::new();
            let mut field_ends = Vec::new();
            if !csv.next_row(&mut row_buf, &mut field_ends)? {
                return Err(io::Error::new(ErrorKind::InvalidData, "empty CSV/TSV input"));
            }
            let mut cols = Vec::with_capacity(field_ends.len());
            let mut start = 0usize;
            for &end in &field_ends {
                let f = std::str::from_utf8(&row_buf[start..end])
                    .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 header: {e}")))?;
                cols.push(f.trim().to_string());
                start = end;
            }
            if cols.is_empty() || cols.iter().all(String::is_empty) {
                return Err(io::Error::new(ErrorKind::InvalidData, "CSV/TSV header row has no column names"));
            }
            disambiguate_column_names(&mut cols);
            Ok(cols)
        }
        DataFormat::Jsonl => {
            let file = File::open(path)?;
            let mut r = BufReader::with_capacity(16 * 1024, file);
            let mut line_buf = Vec::new();
            let mut line_no = 0usize;
            let mut non_empty = 0usize;
            let mut cols: Vec<String> = Vec::new();
            while non_empty < 1024 && read_bounded_line(&mut r, &mut line_buf, MAX_JSONL_LINE_BYTES)? {
                let s = std::str::from_utf8(&line_buf)
                    .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 JSONL: {e}")))?;
                let cleaned = if line_no == 0 { s.strip_prefix('\u{feff}').unwrap_or(s) } else { s };
                line_no += 1;
                let trimmed = cleaned.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(trimmed)
                    .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid JSONL: {e}")))?;
                let Some(obj) = val.as_object() else {
                    return Err(io::Error::new(ErrorKind::InvalidData, "JSONL line must be a JSON object"));
                };
                for k in obj.keys() {
                    if !cols.contains(k) {
                        cols.push(k.clone());
                    }
                }
                non_empty += 1;
            }
            if cols.is_empty() {
                return Err(io::Error::new(ErrorKind::InvalidData, "empty JSONL input"));
            }
            cols.sort();
            Ok(cols)
        }
    }
}

/// Union schema column names across multiple input files while preserving first-seen order.
///
/// # Errors
///
/// Returns any I/O or format error produced while peeking schema columns of an input file.
pub fn peek_union_schema_columns(paths: &[PathBuf]) -> io::Result<Vec<String>> {
    let mut columns = Vec::new();
    for p in paths {
        for c in peek_schema_columns(p)? {
            if !c.is_empty() && !columns.iter().any(|existing| existing == &c) {
                columns.push(c);
            }
        }
    }
    Ok(columns)
}

/// Stream one or more Parquet/CSV/TSV/JSONL files directly into a disk-backed mmap'd [`ExternalRecordStore`]
/// with O(1) heap RAM (zero full-table allocation — scales to 1B+ rows).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`] if `paths` is empty, an I/O error if input or spill files
/// fail, or [`ErrorKind::InvalidData`] if any input file fails to parse.
pub fn ingest_paths_to_external(
    paths: &[PathBuf],
    source_name: &str,
    model: &ModelSpec,
    spill_dir: Option<&Path>,
) -> io::Result<ExternalRecordStore> {
    if paths.is_empty() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "ingest_paths_to_external requires at least one path"));
    }
    let mut columns = peek_union_schema_columns(paths)?;
    let mut push_col = |c: &str| {
        if !c.is_empty() && !columns.iter().any(|existing| existing == c) {
            columns.push(c.to_string());
        }
    };
    // Ensure model-referenced columns are always present even in sparse JSONL files where a field
    // first appears after the schema peek window.
    if let Some(ref id_c) = model.id_column {
        push_col(id_c);
    }
    if let Some(ref disp_c) = model.display_column {
        push_col(disp_c);
    }
    for comp in &model.comparisons {
        push_col(&comp.column);
        if let Some(ref sw) = comp.swap_column {
            push_col(sw);
        }
    }
    for rule in &model.blocking {
        for col in rule.columns() {
            push_col(col);
        }
    }
    for col in &model.rgraph_attribute_columns {
        push_col(col);
    }
    let id_col = model.id_column.as_deref();
    let mut builder = ExternalRecordStoreBuilder::create(columns, model, spill_dir)?;
    let src = builder.intern_source(source_name);
    for p in paths {
        match DataFormat::from_path(p) {
            DataFormat::Parquet => stream_parquet_to_external(&mut builder, p, src, source_name, id_col)?,
            DataFormat::Csv => stream_delimited_to_external(&mut builder, p, b',', src, source_name, id_col)?,
            DataFormat::Tsv => stream_delimited_to_external(&mut builder, p, b'\t', src, source_name, id_col)?,
            DataFormat::Jsonl => stream_jsonl_to_external(&mut builder, p, src, source_name, id_col)?,
        }
    }
    builder.finish()
}

fn stream_delimited_to_external(
    builder: &mut ExternalRecordStoreBuilder,
    path: &Path,
    delimiter: u8,
    src: SourceId,
    source_name: &str,
    id_column: Option<&str>,
) -> io::Result<()> {
    let file = File::open(path)?;
    let mut csv = CsvStreamReader::new(BufReader::with_capacity(64 * 1024, file), delimiter, MAX_CSV_ROW_BYTES);
    csv.strip_utf8_bom()?;
    let mut row_buf = Vec::with_capacity(256);
    let mut field_ends = Vec::with_capacity(16);
    if !csv.next_row(&mut row_buf, &mut field_ends)? {
        return Ok(());
    }
    let mut file_cols = Vec::with_capacity(field_ends.len());
    let mut start = 0usize;
    for &end in &field_ends {
        let f = std::str::from_utf8(&row_buf[start..end])
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 header: {e}")))?;
        file_cols.push(f.trim().to_string());
        start = end;
    }
    disambiguate_column_names(&mut file_cols);
    let col_map: Vec<Option<usize>> = file_cols.iter().map(|c| builder.column_index(c)).collect();
    let id_file_idx = resolve_id_col_idx(&file_cols, id_column);
    let total_cols = builder.column_names().len();
    let mut r_idx = builder.len();

    while csv.next_row(&mut row_buf, &mut field_ends)? {
        if field_ends.is_empty() {
            continue;
        }
        if field_ends.len() == 1 {
            let only = std::str::from_utf8(&row_buf[..field_ends[0]])
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 CSV: {e}")))?;
            if only.trim().is_empty() {
                continue;
            }
        }
        let mut stack_refs: [&str; 32] = [""; 32];
        let mut heap_refs: Vec<&str> = Vec::new();
        let refs: &mut [&str] = if total_cols <= stack_refs.len() {
            &mut stack_refs[..total_cols]
        } else {
            heap_refs.resize(total_cols, "");
            heap_refs.as_mut_slice()
        };
        let mut f_start = 0usize;
        let mut id_val: Option<&str> = None;
        for (c, &f_end) in field_ends.iter().enumerate() {
            let field = std::str::from_utf8(&row_buf[f_start..f_end])
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid UTF-8 CSV: {e}")))?;
            if Some(c) == id_file_idx {
                let t = field.trim();
                if !t.is_empty() {
                    id_val = Some(t);
                }
            }
            if let Some(&Some(target_ci)) = col_map.get(c) {
                refs[target_ci] = field;
            }
            f_start = f_end;
        }
        if let Some(k) = id_val {
            builder.push_row(k, src, refs)?;
        } else {
            let fallback = format!("{source_name}_{r_idx}");
            builder.push_row(&fallback, src, refs)?;
        }
        r_idx += 1;
    }
    Ok(())
}

fn stream_jsonl_to_external(
    builder: &mut ExternalRecordStoreBuilder,
    path: &Path,
    src: SourceId,
    source_name: &str,
    id_column: Option<&str>,
) -> io::Result<()> {
    let file = File::open(path)?;
    let mut r = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = Vec::with_capacity(1024);
    let total_cols = builder.column_names().len();
    let col_names: Vec<String> = builder.column_names().to_vec();
    let mut line_no = 0usize;

    while read_bounded_line(&mut r, &mut line_buf, MAX_JSONL_LINE_BYTES)? {
        let cur = line_no;
        line_no += 1;
        let s = std::str::from_utf8(&line_buf)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("JSONL UTF-8 error: {e}")))?;
        let cleaned = if cur == 0 { s.strip_prefix('\u{feff}').unwrap_or(s) } else { s };
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("JSONL parse error: {e}")))?;
        let Some(obj) = val.as_object() else {
            return Err(io::Error::new(ErrorKind::InvalidData, "JSONL line must be a JSON object"));
        };
        let cells: Vec<Cow<'_, str>> =
            col_names.iter().map(|c| obj.get(c).map_or(Cow::Borrowed(""), json_value_to_string)).collect();
        let refs: Vec<&str> = cells.iter().map(Cow::as_ref).collect();
        debug_assert_eq!(refs.len(), total_cols);
        let key = resolve_json_obj_id(obj, id_column).unwrap_or_else(|| format!("{source_name}_{}", builder.len()));
        builder.push_row(&key, src, &refs)?;
    }
    Ok(())
}

fn stream_parquet_to_external(
    builder: &mut ExternalRecordStoreBuilder,
    path: &Path,
    src: SourceId,
    source_name: &str,
    id_column: Option<&str>,
) -> io::Result<()> {
    let file = File::open(path)?;
    let pq_builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("{}: {e}", path.display())))?;
    let reader = pq_builder
        .with_batch_size(8192)
        .build()
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("{}: {e}", path.display())))?;
    let total_cols = builder.column_names().len();

    for batch_res in reader {
        let batch = batch_res.map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
        let schema = batch.schema();
        let n_rows = batch.num_rows();
        let n_cols = batch.num_columns();
        if n_rows == 0 || n_cols == 0 {
            continue;
        }
        let mut batch_cols: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        disambiguate_column_names(&mut batch_cols);
        let col_map: Vec<Option<usize>> = batch_cols.iter().map(|c| builder.column_index(c)).collect();
        let id_batch_idx = resolve_id_col_idx(&batch_cols, id_column);

        let utf8_cols: Vec<Option<&StringArray>> =
            (0..n_cols).map(|c| batch.column(c).as_any().downcast_ref::<StringArray>()).collect();
        let large_utf8_cols: Vec<Option<&LargeStringArray>> =
            (0..n_cols).map(|c| batch.column(c).as_any().downcast_ref::<LargeStringArray>()).collect();
        let view_utf8_cols: Vec<Option<&StringViewArray>> =
            (0..n_cols).map(|c| batch.column(c).as_any().downcast_ref::<StringViewArray>()).collect();

        let mut scratch: Vec<Cow<'_, str>> = vec![Cow::Borrowed(""); total_cols];
        for r in 0..n_rows {
            for (c, &t_opt) in col_map.iter().enumerate() {
                if let Some(ti) = t_opt
                    && utf8_cols[c].is_none()
                    && large_utf8_cols[c].is_none()
                    && view_utf8_cols[c].is_none()
                {
                    scratch[ti] = arrow_value_to_string(batch.column(c).as_ref(), r);
                }
            }
            let mut stack_refs: [&str; 32] = [""; 32];
            let mut heap_refs: Vec<&str> = Vec::new();
            let refs: &mut [&str] = if total_cols <= stack_refs.len() {
                &mut stack_refs[..total_cols]
            } else {
                heap_refs.resize(total_cols, "");
                heap_refs.as_mut_slice()
            };
            for (c, &t_opt) in col_map.iter().enumerate() {
                let Some(ti) = t_opt else { continue };
                if let Some(a) = utf8_cols[c] {
                    if !a.is_null(r) {
                        refs[ti] = a.value(r);
                    }
                } else if let Some(a) = large_utf8_cols[c] {
                    if !a.is_null(r) {
                        refs[ti] = a.value(r);
                    }
                } else if let Some(a) = view_utf8_cols[c] {
                    if !a.is_null(r) {
                        refs[ti] = a.value(r);
                    }
                } else {
                    refs[ti] = scratch[ti].as_ref();
                }
            }
            let key_opt = id_batch_idx.and_then(|bi| col_map[bi]).map(|ti| refs[ti].trim()).filter(|s| !s.is_empty());
            if let Some(k) = key_opt {
                builder.push_row(k, src, refs)?;
            } else {
                let fallback = format!("{source_name}_{}", builder.len());
                builder.push_row(&fallback, src, refs)?;
            }
        }
    }
    Ok(())
}

/// Stream cluster assignments directly from an [`ExternalRecordStore`] + [`ExternalClusterResult`]
/// in CSV, TSV, JSONL, or chunked Parquet format (bounded RAM for 1B+ rows).
///
/// # Errors
///
/// Returns an I/O error if the output file cannot be created or written, or
/// [`ErrorKind::InvalidData`] if Parquet batch encoding fails.
#[expect(
    clippy::cast_possible_truncation,
    reason = "ExternalRecordStore row indices and cluster sizes are bounded by u32 RecordId capacity"
)]
pub fn write_clusters_external(
    path: &Path,
    store: &ExternalRecordStore,
    clusters: &ExternalClusterResult,
) -> io::Result<()> {
    ensure_parent_dir(path)?;
    let n = store.len();
    match DataFormat::from_path(path) {
        DataFormat::Csv | DataFormat::Tsv => {
            let delim = if DataFormat::from_path(path) == DataFormat::Tsv { '\t' } else { ',' };
            let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
            writeln!(
                w,
                "record_id{delim}record_key{delim}source{delim}cluster_id{delim}cluster_size{delim}cluster_confidence"
            )?;
            for r in 0..n {
                let rid = RecordId(r as u32);
                let cid = ClusterId(clusters.record_to_cluster[r]);
                let c_sz = clusters.members_of(cid).len();
                let conf = clusters.cluster_confidence[cid.as_usize()];
                writeln!(
                    w,
                    "{r}{d}{}{d}{}{d}{}{d}{c_sz}{d}{conf:.6}",
                    csv_escape(store.record_key(rid), delim),
                    csv_escape(store.source_name(store.source_id(rid)), delim),
                    cid.0,
                    d = delim
                )?;
            }
            w.flush()
        }
        DataFormat::Jsonl => {
            let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
            for r in 0..n {
                let rid = RecordId(r as u32);
                let cid = ClusterId(clusters.record_to_cluster[r]);
                let obj = serde_json::json!({
                    "record_id": r as u32,
                    "record_key": store.record_key(rid),
                    "source": store.source_name(store.source_id(rid)),
                    "cluster_id": cid.0,
                    "cluster_size": clusters.members_of(cid).len(),
                    "cluster_confidence": clusters.cluster_confidence[cid.as_usize()],
                });
                writeln!(w, "{obj}")?;
            }
            w.flush()
        }
        DataFormat::Parquet => {
            let schema = Arc::new(Schema::new(vec![
                Field::new("record_id", DataType::UInt32, false),
                Field::new("record_key", DataType::Utf8, false),
                Field::new("source", DataType::Utf8, false),
                Field::new("cluster_id", DataType::UInt32, false),
                Field::new("cluster_size", DataType::UInt32, false),
                Field::new("cluster_confidence", DataType::Float32, false),
            ]));
            let mut writer = create_parquet_writer(path, Arc::clone(&schema))?;
            let mut start = 0usize;
            while start < n {
                let end = (start + PARQUET_ROW_GROUP_ROWS).min(n);
                let rec_ids: Vec<u32> = (start as u32..end as u32).collect();
                let rec_keys: Vec<&str> = (start..end).map(|r| store.record_key(RecordId(r as u32))).collect();
                let sources: Vec<&str> =
                    (start..end).map(|r| store.source_name(store.source_id(RecordId(r as u32)))).collect();
                let cids: Vec<u32> = clusters.record_to_cluster[start..end].to_vec();
                let csizes: Vec<u32> = cids.iter().map(|&c| clusters.members_of(ClusterId(c)).len() as u32).collect();
                let confs: Vec<f32> = cids.iter().map(|&c| clusters.cluster_confidence[c as usize]).collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(UInt32Array::from(rec_ids)),
                        Arc::new(StringArray::from(rec_keys)),
                        Arc::new(StringArray::from(sources)),
                        Arc::new(UInt32Array::from(cids)),
                        Arc::new(UInt32Array::from(csizes)),
                        Arc::new(Float32Array::from(confs)),
                    ],
                )
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                writer.write(&batch).map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                start = end;
            }
            writer.close().map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            Ok(())
        }
    }
}

/// Stream scored pairs directly from [`ExternalScoredPairs`] to CSV, TSV, JSONL, or chunked Parquet.
///
/// # Errors
///
/// Returns an I/O error if the output file or pair stream fails, or [`ErrorKind::InvalidData`] if
/// Parquet batch encoding fails.
pub fn write_pairs_external(path: &Path, store: &ExternalRecordStore, pairs: &ExternalScoredPairs) -> io::Result<()> {
    ensure_parent_dir(path)?;
    match DataFormat::from_path(path) {
        DataFormat::Csv | DataFormat::Tsv => {
            let delim = if DataFormat::from_path(path) == DataFormat::Tsv { '\t' } else { ',' };
            let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
            writeln!(
                w,
                "left_id{delim}right_id{delim}left_key{delim}right_key{delim}match_weight{delim}match_probability{delim}vetoed"
            )?;
            pairs.for_each(|p| {
                writeln!(
                    w,
                    "{}{d}{}{d}{}{d}{}{d}{:.4}{d}{:.6}{d}{}",
                    p.left.0,
                    p.right.0,
                    csv_escape(store.record_key(p.left), delim),
                    csv_escape(store.record_key(p.right), delim),
                    p.weight,
                    p.probability,
                    p.vetoed,
                    d = delim,
                )
            })?;
            w.flush()
        }
        DataFormat::Jsonl => {
            let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
            pairs.for_each(|p| {
                let obj = serde_json::json!({
                    "left_id": p.left.0,
                    "right_id": p.right.0,
                    "left_key": store.record_key(p.left),
                    "right_key": store.record_key(p.right),
                    "match_weight": p.weight,
                    "match_probability": p.probability,
                    "vetoed": p.vetoed,
                });
                writeln!(w, "{obj}")
            })?;
            w.flush()
        }
        DataFormat::Parquet => {
            let schema = Arc::new(Schema::new(vec![
                Field::new("left_id", DataType::UInt32, false),
                Field::new("right_id", DataType::UInt32, false),
                Field::new("left_key", DataType::Utf8, false),
                Field::new("right_key", DataType::Utf8, false),
                Field::new("match_weight", DataType::Float32, false),
                Field::new("match_probability", DataType::Float32, false),
                Field::new("vetoed", DataType::Boolean, false),
            ]));
            let mut writer = create_parquet_writer(path, Arc::clone(&schema))?;
            let mut chunk: Vec<ScoredPair> = Vec::with_capacity(PARQUET_ROW_GROUP_ROWS);
            let flush_chunk = |w: &mut ArrowWriter<File>, buf: &mut Vec<ScoredPair>| -> io::Result<()> {
                if buf.is_empty() {
                    return Ok(());
                }
                let left_ids: Vec<u32> = buf.iter().map(|p| p.left.0).collect();
                let right_ids: Vec<u32> = buf.iter().map(|p| p.right.0).collect();
                let left_keys: Vec<&str> = buf.iter().map(|p| store.record_key(p.left)).collect();
                let right_keys: Vec<&str> = buf.iter().map(|p| store.record_key(p.right)).collect();
                let weights: Vec<f32> = buf.iter().map(|p| p.weight).collect();
                let probs: Vec<f32> = buf.iter().map(|p| p.probability).collect();
                let vetoes: Vec<bool> = buf.iter().map(|p| p.vetoed).collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(UInt32Array::from(left_ids)),
                        Arc::new(UInt32Array::from(right_ids)),
                        Arc::new(StringArray::from(left_keys)),
                        Arc::new(StringArray::from(right_keys)),
                        Arc::new(Float32Array::from(weights)),
                        Arc::new(Float32Array::from(probs)),
                        Arc::new(BooleanArray::from(vetoes)),
                    ],
                )
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                w.write(&batch).map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                buf.clear();
                Ok(())
            };
            pairs.for_each(|p| {
                chunk.push(p);
                if chunk.len() >= PARQUET_ROW_GROUP_ROWS {
                    flush_chunk(&mut writer, &mut chunk)?;
                }
                Ok(())
            })?;
            flush_chunk(&mut writer, &mut chunk)?;
            writer.close().map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            Ok(())
        }
    }
}

/// Stream Golden Records directly from [`ExternalRecordStore`] + [`ExternalClusterResult`] to CSV, TSV, JSONL, or chunked Parquet.
///
/// # Errors
///
/// Returns an I/O error if the output file cannot be created or written, or
/// [`ErrorKind::InvalidData`] if JSON or Parquet serialization fails.
#[expect(
    clippy::implicit_hasher,
    reason = "public survivorship API takes standard HashMap<String, SurvivorshipStrategy>"
)]
pub fn write_golden_records_external(
    path: &Path,
    store: &ExternalRecordStore,
    clusters: &ExternalClusterResult,
    survivorship: &HashMap<String, SurvivorshipStrategy>,
) -> io::Result<()> {
    ensure_parent_dir(path)?;
    let columns = store.column_names();
    match DataFormat::from_path(path) {
        DataFormat::Csv | DataFormat::Tsv => {
            let delim = if DataFormat::from_path(path) == DataFormat::Tsv { '\t' } else { ',' };
            let out_col_names = disambiguate_golden_columns(columns);
            let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
            write!(w, "cluster_id{delim}member_count{delim}confidence")?;
            for c in &out_col_names {
                write!(w, "{delim}{}", csv_escape(c, delim))?;
            }
            writeln!(w)?;
            stream_golden_records(store, clusters, survivorship, |g| {
                write!(w, "{}{d}{}{d}{:.6}", g.cluster_id, g.member_count, g.confidence, d = delim)?;
                for c in columns {
                    let val = g.fields.get(c).map_or("", String::as_str);
                    write!(w, "{delim}{}", csv_escape(val, delim))?;
                }
                writeln!(w)
            })?;
            w.flush()
        }
        DataFormat::Jsonl => {
            let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
            stream_golden_records(store, clusters, survivorship, |g| {
                let line = serde_json::to_string(g).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
                writeln!(w, "{line}")
            })?;
            w.flush()
        }
        DataFormat::Parquet => {
            let out_col_names = disambiguate_golden_columns(columns);
            let mut fields = vec![
                Field::new("cluster_id", DataType::UInt32, false),
                Field::new("member_count", DataType::UInt32, false),
                Field::new("confidence", DataType::Float32, false),
            ];
            for out_name in &out_col_names {
                fields.push(Field::new(out_name, DataType::Utf8, false));
            }
            let schema = Arc::new(Schema::new(fields));
            let mut writer = create_parquet_writer(path, Arc::clone(&schema))?;
            let mut chunk: Vec<GoldenRecord> = Vec::with_capacity(PARQUET_ROW_GROUP_ROWS);
            let flush_chunk = |w: &mut ArrowWriter<File>, buf: &mut Vec<GoldenRecord>| -> io::Result<()> {
                if buf.is_empty() {
                    return Ok(());
                }
                let mut arrays: Vec<Arc<dyn Array>> = vec![
                    Arc::new(UInt32Array::from(buf.iter().map(|g| g.cluster_id).collect::<Vec<_>>())),
                    Arc::new(UInt32Array::from(
                        buf.iter().map(|g| u32::try_from(g.member_count).unwrap_or(u32::MAX)).collect::<Vec<_>>(),
                    )),
                    Arc::new(Float32Array::from(buf.iter().map(|g| g.confidence).collect::<Vec<_>>())),
                ];
                for col in columns {
                    let vals: Vec<&str> = buf.iter().map(|g| g.fields.get(col).map_or("", String::as_str)).collect();
                    arrays.push(Arc::new(StringArray::from(vals)));
                }
                let batch = RecordBatch::try_new(Arc::clone(&schema), arrays)
                    .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                w.write(&batch).map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
                buf.clear();
                Ok(())
            };
            stream_golden_records(store, clusters, survivorship, |g| {
                chunk.push(g.clone());
                if chunk.len() >= PARQUET_ROW_GROUP_ROWS {
                    flush_chunk(&mut writer, &mut chunk)?;
                }
                Ok(())
            })?;
            flush_chunk(&mut writer, &mut chunk)?;
            writer.close().map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            Ok(())
        }
    }
}

fn create_parquet_writer(path: &Path, schema: Arc<Schema>) -> io::Result<ArrowWriter<File>> {
    let file = File::create(path)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_row_count(Some(PARQUET_ROW_GROUP_ROWS))
        .build();
    ArrowWriter::try_new(file, schema, Some(props)).map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))
}

fn disambiguate_column_names(columns: &mut [String]) {
    let reserved: std::collections::HashSet<String> = columns.iter().filter(|c| !c.is_empty()).cloned().collect();
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(columns.len());
    for col in columns.iter_mut() {
        let base = if col.is_empty() { "col".to_string() } else { col.clone() };
        let count = seen.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count > 1 || col.is_empty() {
            let mut n = *count;
            let mut cand = format!("{base}_{n}");
            while seen.contains_key(&cand) || reserved.contains(&cand) {
                n += 1;
                cand = format!("{base}_{n}");
            }
            seen.insert(cand.clone(), 1);
            *col = cand;
        }
    }
}

fn ensure_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn disambiguate_golden_columns(columns: &[String]) -> Vec<String> {
    let mut used: std::collections::HashSet<String> =
        ["cluster_id", "member_count", "confidence"].into_iter().map(String::from).collect();
    let mut out = Vec::with_capacity(columns.len());
    for col in columns {
        let mut cand = if used.contains(col) { format!("attr_{col}") } else { col.clone() };
        let mut suffix = 2usize;
        while used.contains(&cand) {
            cand = format!("attr_{col}_{suffix}");
            suffix += 1;
        }
        used.insert(cand.clone());
        out.push(cand);
    }
    out
}

fn resolve_json_map_id<'a>(map: &'a HashMap<String, String>, id_column: Option<&str>) -> Option<&'a str> {
    if let Some(c) = id_column
        && let Some(v) = map.get(c).map(|s| s.trim()).filter(|s| !s.is_empty())
    {
        return Some(v);
    }
    for cand in ["id", "record_id", "rec_id"] {
        if let Some(v) = map.get(cand).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            return Some(v);
        }
    }
    for (k, v) in map {
        if matches!(k.to_ascii_lowercase().as_str(), "id" | "record_id" | "rec_id") {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
}

fn resolve_json_obj_id(obj: &serde_json::Map<String, serde_json::Value>, id_column: Option<&str>) -> Option<String> {
    if let Some(c) = id_column
        && let Some(v) = obj.get(c)
    {
        let s = json_value_to_string(v);
        let t = s.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    for cand in ["id", "record_id", "rec_id"] {
        if let Some(v) = obj.get(cand) {
            let s = json_value_to_string(v);
            let t = s.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    for (k, v) in obj {
        if matches!(k.to_ascii_lowercase().as_str(), "id" | "record_id" | "rec_id") {
            let s = json_value_to_string(v);
            let t = s.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn resolve_id_col_idx(columns: &[String], id_column: Option<&str>) -> Option<usize> {
    if let Some(name) = id_column
        && let Some(pos) = columns.iter().position(|c| c == name)
    {
        return Some(pos);
    }
    columns.iter().position(|c| matches!(c.to_ascii_lowercase().as_str(), "id" | "record_id" | "rec_id"))
}

fn json_value_to_string(v: &serde_json::Value) -> Cow<'_, str> {
    match v {
        serde_json::Value::Null => Cow::Borrowed(""),
        serde_json::Value::String(s) => Cow::Borrowed(s.as_str()),
        serde_json::Value::Number(n) => Cow::Owned(n.to_string()),
        serde_json::Value::Bool(true) => Cow::Borrowed("true"),
        serde_json::Value::Bool(false) => Cow::Borrowed("false"),
        serde_json::Value::Array(a) if a.is_empty() => Cow::Borrowed(""),
        serde_json::Value::Object(o) if o.is_empty() => Cow::Borrowed(""),
        other => Cow::Owned(other.to_string()),
    }
}

fn arrow_value_to_string(arr: &dyn Array, row: usize) -> Cow<'_, str> {
    arrow_value_to_string_depth(arr, row, 0)
}

fn arrow_value_to_string_depth(arr: &dyn Array, row: usize, depth: u8) -> Cow<'_, str> {
    if arr.is_null(row) || depth > MAX_ARROW_DICT_DEPTH {
        return Cow::Borrowed("");
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return Cow::Borrowed(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        return Cow::Borrowed(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
        return Cow::Borrowed(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int16Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int8Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt16Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt8Array>() {
        return Cow::Owned(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        let v = a.value(row);
        return if v.is_finite() { Cow::Owned(v.to_string()) } else { Cow::Borrowed("") };
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        let v = a.value(row);
        return if v.is_finite() { Cow::Owned(v.to_string()) } else { Cow::Borrowed("") };
    }
    if let Some(a) = arr.as_any().downcast_ref::<BooleanArray>() {
        return Cow::Borrowed(if a.value(row) { "true" } else { "false" });
    }
    if let Some(a) = arr.as_any().downcast_ref::<Date32Array>() {
        return Cow::Owned(civil_iso_from_days(i64::from(a.value(row))));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Date64Array>() {
        return Cow::Owned(civil_iso_from_days(a.value(row).div_euclid(86_400_000)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampSecondArray>() {
        return Cow::Owned(civil_iso_from_days(a.value(row).div_euclid(86_400)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampMillisecondArray>() {
        return Cow::Owned(civil_iso_from_days(a.value(row).div_euclid(86_400_000)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampMicrosecondArray>() {
        return Cow::Owned(civil_iso_from_days(a.value(row).div_euclid(86_400_000_000)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<TimestampNanosecondArray>() {
        return Cow::Owned(civil_iso_from_days(a.value(row).div_euclid(86_400_000_000_000)));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Decimal128Array>() {
        return Cow::Owned(a.value_as_string(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Decimal256Array>() {
        return Cow::Owned(a.value_as_string(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<ListArray>() {
        return Cow::Owned(list_elem_to_json(a.value(row).as_ref(), depth + 1));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeListArray>() {
        return Cow::Owned(list_elem_to_json(a.value(row).as_ref(), depth + 1));
    }
    if let Some(a) = arr.as_any().downcast_ref::<FixedSizeListArray>() {
        return Cow::Owned(list_elem_to_json(a.value(row).as_ref(), depth + 1));
    }
    if let Some(s) = dictionary_value_to_string(arr, row, depth) {
        return s;
    }
    Cow::Borrowed("")
}

fn list_elem_to_json(values: &dyn Array, depth: u8) -> String {
    if depth > MAX_ARROW_DICT_DEPTH || values.is_empty() {
        return String::new();
    }
    let mut items = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        let s = arrow_value_to_string_depth(values, i, depth);
        if !s.is_empty() {
            items.push(s.into_owned());
        }
    }
    if items.is_empty() { String::new() } else { serde_json::to_string(&items).unwrap_or_default() }
}

fn dictionary_value_to_string(arr: &dyn Array, row: usize, depth: u8) -> Option<Cow<'_, str>> {
    if depth >= MAX_ARROW_DICT_DEPTH {
        return Some(Cow::Borrowed(""));
    }
    macro_rules! try_dict {
        ($kt:ty) => {
            if let Some(dict) = arr.as_any().downcast_ref::<DictionaryArray<$kt>>() {
                let Some(key) = dict.key(row) else {
                    return Some(Cow::Borrowed(""));
                };
                if key >= dict.values().len() {
                    return Some(Cow::Borrowed(""));
                }
                return Some(arrow_value_to_string_depth(dict.values().as_ref(), key, depth + 1));
            }
        };
    }
    try_dict!(Int8Type);
    try_dict!(Int16Type);
    try_dict!(Int32Type);
    try_dict!(Int64Type);
    try_dict!(UInt8Type);
    try_dict!(UInt16Type);
    try_dict!(UInt32Type);
    try_dict!(UInt64Type);
    None
}

/// Howard Hinnant's civil-from-days conversion (days since `1970-01-01` -> `YYYY-MM-DD`).
fn civil_iso_from_days(days: i64) -> String {
    let clamped = days.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let z = clamped + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097).cast_unsigned();
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe.cast_signed() + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}

/// RFC-4180 CSV/TSV parser handling quoted fields, doubled quotes `""`, and embedded newlines.
#[must_use]
pub fn parse_csv_rows(input: &str, delimiter: u8) -> Vec<Vec<String>> {
    let delim = delimiter as char;
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if ch == '"' && field.is_empty() {
            in_quotes = true;
        } else if ch == delim {
            row.push(std::mem::take(&mut field));
        } else if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else if ch == '\n' {
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else {
            field.push(ch);
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn csv_escape(s: &str, delim: char) -> Cow<'_, str> {
    if s.contains(delim) || s.contains('"') || s.contains('\n') || s.contains('\r') {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            if ch == '"' {
                out.push_str("\"\"");
            } else {
                out.push(ch);
            }
        }
        out.push('"');
        Cow::Owned(out)
    } else {
        Cow::Borrowed(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_and_parquet_roundtrip() {
        let csv = "id,name,city\nr1,\"ТОО \"\"Астана-Строй\"\"\",Астана\nr2,ASTANA STROY LLP,Astana\n";
        let table = read_delimited_str(csv, b',', "crm", Some("id")).expect("csv parse");
        assert_eq!(table.len(), 2);
        assert_eq!(table.get_by_name(RecordId(0), "name"), "ТОО \"Астана-Строй\"");

        // Write and read back Parquet via golden records
        let tmp_dir = std::env::temp_dir().join(format!("rmatch_io_test_{}", std::process::id()));
        fs::create_dir_all(&tmp_dir).unwrap();
        let pq_path = tmp_dir.join("golden.parquet");
        let golden = vec![GoldenRecord {
            cluster_id: 0,
            member_count: 2,
            member_ids: vec!["r1".into(), "r2".into()],
            confidence: 0.98,
            fields: [("name".into(), "ТОО Астана-Строй".into()), ("city".into(), "Астана".into())]
                .into_iter()
                .collect(),
            lineage: std::collections::BTreeMap::new(),
        }];
        write_golden_records(&pq_path, &["name".into(), "city".into()], &golden).expect("write parquet");
        let read_back = read_parquet_file(&pq_path, "pq", None).expect("read parquet");
        assert_eq!(read_back.len(), 1);
        assert_eq!(read_back.get_by_name(RecordId(0), "name"), "ТОО Астана-Строй");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn arrow_ingest_preserves_date64_timestamp_and_dictionary_columns() {
        let dict_vals = StringArray::from(vec!["Астана", "Алматы"]);
        let dict_keys = Int32Array::from(vec![Some(0), Some(1)]);
        let dict_arr = DictionaryArray::<Int32Type>::try_new(dict_keys, Arc::new(dict_vals)).unwrap();

        // 1990-05-14 is day 7438 since 1970-01-01
        let d64 = Date64Array::from(vec![7438_i64 * 86_400_000, 0]);
        let ts_ms = TimestampMillisecondArray::from(vec![7438_i64 * 86_400_000, 86_400_000]);

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("city", dict_arr.data_type().clone(), true),
            Field::new("dob_d64", DataType::Date64, false),
            Field::new("created_ts", ts_ms.data_type().clone(), false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from(vec!["r1", "r2"])), Arc::new(dict_arr), Arc::new(d64), Arc::new(ts_ms)],
        )
        .unwrap();

        let mut table = RecordTable::new(Vec::new());
        let src = table.intern_source("arrow");
        append_record_batch(&mut table, &batch, src, "arrow", Some("id")).unwrap();
        assert_eq!(table.get_by_name(RecordId(0), "city"), "Астана");
        assert_eq!(table.get_by_name(RecordId(1), "city"), "Алматы");
        assert_eq!(table.get_by_name(RecordId(0), "dob_d64"), "1990-05-14");
        assert_eq!(table.get_by_name(RecordId(1), "dob_d64"), "1970-01-01");
        assert_eq!(table.get_by_name(RecordId(0), "created_ts"), "1990-05-14");
        assert_eq!(table.get_by_name(RecordId(1), "created_ts"), "1970-01-02");
    }

    /// Tiny chunked `BufRead` adapter to verify multi-byte UTF-8, BOM, `\r\n`, and `""` across buffer boundaries.
    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        chunk: usize,
    }

    impl io::Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let rem = &self.data[self.pos..];
            let n = rem.len().min(buf.len()).min(self.chunk);
            buf[..n].copy_from_slice(&rem[..n]);
            self.pos += n;
            Ok(n)
        }
    }

    impl BufRead for ChunkedReader<'_> {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            let rem = &self.data[self.pos..];
            let n = rem.len().min(self.chunk);
            Ok(&rem[..n])
        }

        fn consume(&mut self, amt: usize) {
            self.pos += amt;
        }
    }

    #[test]
    fn streaming_csv_handles_bom_quotes_multiline_and_tiny_chunks() {
        let payload = concat!(
            "\u{feff}\"id\",\"name\",\"note\",\"city\"\r\n",
            "r1,\"ТОО \"\"Астана-Строй\"\"\",\"line1\r\nline2, with comma\",Астана\r\n",
            "\r\n",
            "r2,\"Нұрлан\nАхметов\",\"\"\"quoted\"\"\",\r\n",
            "r3,Bare CR row,plain,Алматы\r",
            "r4,Trailing Empty,note,"
        );

        for chunk in [1, 2, 3, 7, 64] {
            let reader = ChunkedReader { data: payload.as_bytes(), pos: 0, chunk };
            let table = read_delimited_reader(reader, b',', "crm", Some("id")).expect("stream csv");
            assert_eq!(table.len(), 4, "chunk={chunk}");
            assert_eq!(table.record_key(RecordId(0)), "r1");
            assert_eq!(table.get_by_name(RecordId(0), "name"), "ТОО \"Астана-Строй\"");
            assert_eq!(table.get_by_name(RecordId(0), "note"), "line1\r\nline2, with comma");
            assert_eq!(table.get_by_name(RecordId(0), "city"), "Астана");

            assert_eq!(table.record_key(RecordId(1)), "r2");
            assert_eq!(table.get_by_name(RecordId(1), "name"), "Нұрлан\nАхметов");
            assert_eq!(table.get_by_name(RecordId(1), "note"), "\"quoted\"");
            assert_eq!(table.get_by_name(RecordId(1), "city"), "");

            assert_eq!(table.record_key(RecordId(2)), "r3");
            assert_eq!(table.get_by_name(RecordId(2), "city"), "Алматы");

            assert_eq!(table.record_key(RecordId(3)), "r4");
            assert_eq!(table.get_by_name(RecordId(3), "city"), "");
        }
    }

    #[test]
    fn streaming_tsv_and_file_ingest_handle_bom_and_multiline_fields() {
        let tmp_dir = std::env::temp_dir().join(format!("rmatch_io_stream_test_{}", std::process::id()));
        fs::create_dir_all(&tmp_dir).unwrap();
        let tsv_path = tmp_dir.join("entities.tsv");
        let tsv_content = "\u{feff}id\tname\taddress\n\
            k1\t\"ТОО \"\"КазТранс\"\"\"\t\"г. Астана,\nпр. Кабанбай батыра\t15\"\n\
            k2\t\"\"\tАлматы\n";
        fs::write(&tsv_path, tsv_content.as_bytes()).unwrap();

        let table = read_table(&tsv_path, "tsv_src", Some("id")).expect("stream tsv file");
        assert_eq!(table.len(), 2);
        assert_eq!(table.record_key(RecordId(0)), "k1");
        assert_eq!(table.get_by_name(RecordId(0), "name"), "ТОО \"КазТранс\"");
        assert_eq!(table.get_by_name(RecordId(0), "address"), "г. Астана,\nпр. Кабанбай батыра\t15");
        assert_eq!(table.record_key(RecordId(1)), "k2");
        assert_eq!(table.get_by_name(RecordId(1), "name"), "");
        assert_eq!(table.get_by_name(RecordId(1), "address"), "Алматы");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn streaming_csv_handles_non_bom_ef_prefix_empty_and_invalid_utf8() {
        // Non-BOM UTF-8 starting with 0xEF (`ﬀ` = EF AC 80) must be preserved intact
        let ligature_csv = "\u{fb00},val\n1,ok\n";
        let reader = ChunkedReader { data: ligature_csv.as_bytes(), pos: 0, chunk: 1 };
        let tbl = read_delimited_reader(reader, b',', "src", None).expect("ligature header");
        assert_eq!(tbl.column_names()[0], "\u{fb00}");
        assert_eq!(tbl.len(), 1);

        // Empty and BOM-only files fail cleanly
        assert!(read_delimited_reader(&b""[..], b',', "src", None).is_err());
        assert!(read_delimited_reader(&b"\xEF\xBB\xBF"[..], b',', "src", None).is_err());

        // Split invalid UTF-8 bytes across adjacent fields (0xC3 | 0xA9 would concatenate into 'é') must error cleanly
        let bad_utf8 = b"id,a,b\n1,\xC3,\xA9\n";
        let err = read_delimited_reader(&bad_utf8[..], b',', "src", Some("id")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn streaming_csv_handles_wide_tables_ragged_rows_unclosed_quotes_and_row_limit() {
        // 1. Wide table (>32 columns) exercises the heap_refs fallback path
        let header = (0..40).map(|i| format!("c{i}")).collect::<Vec<_>>().join(",");
        let row = (0..40).map(|i| format!("v{i}")).collect::<Vec<_>>().join(",");
        let wide_csv = format!("{header}\n{row}\n");
        let wide_tbl = read_delimited_str(&wide_csv, b',', "wide", Some("c0")).expect("wide csv");
        assert_eq!(wide_tbl.column_names().len(), 40);
        assert_eq!(wide_tbl.len(), 1);
        assert_eq!(wide_tbl.record_key(RecordId(0)), "v0");
        assert_eq!(wide_tbl.get_by_name(RecordId(0), "c39"), "v39");

        // 2. Ragged short and wide rows + interior quote in unquoted TSV field + quoted empty EOF
        let ragged = "id\tname\tcity\n\
            r1\t10\" Pipe\n\
            r2\tAlpha\tAstana\textra_ignored\n\
            r3\tBeta\t\"\"";
        let rag_tbl = read_delimited_reader(
            ChunkedReader { data: ragged.as_bytes(), pos: 0, chunk: 2 },
            b'\t',
            "rag",
            Some("id"),
        )
        .expect("ragged tsv");
        assert_eq!(rag_tbl.len(), 3);
        assert_eq!(rag_tbl.get_by_name(RecordId(0), "name"), "10\" Pipe");
        assert_eq!(rag_tbl.get_by_name(RecordId(0), "city"), "");
        assert_eq!(rag_tbl.get_by_name(RecordId(1), "city"), "Astana");
        assert_eq!(rag_tbl.get_by_name(RecordId(2), "city"), "");

        // 3. Unclosed quoted field at EOF must fail with InvalidData (not silently corrupt rows)
        let unclosed = "id,name\n1,\"unclosed quote\n2,Alice\n";
        let err = read_delimited_str(unclosed, b',', "bad", Some("id")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("unclosed quoted field"));

        // 4. Oversized row / unclosed-quote memory DoS is bounded by max_row_bytes
        let huge_unclosed = format!("id,name\n1,\"{}", "x".repeat(256));
        let err = read_delimited_reader_with_limit(huge_unclosed.as_bytes(), b',', "dos", Some("id"), 64).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("exceeds maximum size"));
    }

    #[test]
    fn non_finite_floats_duplicate_columns_jsonl_bom_and_caps_handled_safely() {
        // 1. Float32/Float64 NaN and +/-Inf map to "" (never literal "NaN"/"inf")
        let f64_arr =
            Float64Array::from(vec![Some(12.5), Some(f64::NAN), Some(f64::INFINITY), Some(f64::NEG_INFINITY)]);
        let f32_arr =
            Float32Array::from(vec![Some(1.25), Some(f32::NAN), Some(f32::INFINITY), Some(f32::NEG_INFINITY)]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("price", DataType::Float64, true),
            Field::new("price", DataType::Float32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from(vec!["a", "b", "c", "d"])), Arc::new(f64_arr), Arc::new(f32_arr)],
        )
        .unwrap();
        let mut table = RecordTable::new(Vec::new());
        let src = table.intern_source("arrow");
        append_record_batch(&mut table, &batch, src, "arrow", Some("id")).unwrap();
        assert_eq!(table.column_names(), &["id", "price", "price_2"]);
        assert_eq!(table.get_by_name(RecordId(0), "price"), "12.5");
        assert_eq!(table.get_by_name(RecordId(1), "price"), "");
        assert_eq!(table.get_by_name(RecordId(2), "price"), "");
        assert_eq!(table.get_by_name(RecordId(3), "price"), "");
        assert_eq!(table.get_by_name(RecordId(1), "price_2"), "");

        // 2. Duplicate CSV columns are disambiguated without hijacking existing _2 columns
        let dup_csv = "id,name,name\n1,Alice,Alicia\n";
        let dup_tbl = read_delimited_str(dup_csv, b',', "dup", Some("id")).unwrap();
        assert_eq!(dup_tbl.column_names(), &["id", "name", "name_2"]);
        assert_eq!(dup_tbl.get_by_name(RecordId(0), "name"), "Alice");
        assert_eq!(dup_tbl.get_by_name(RecordId(0), "name_2"), "Alicia");

        let collide_csv = "a,a,a_2\n1,2,3\n";
        let collide_tbl = read_delimited_str(collide_csv, b',', "dup2", None).unwrap();
        assert_eq!(collide_tbl.column_names(), &["a", "a_3", "a_2"]);
        assert_eq!(collide_tbl.get_by_name(RecordId(0), "a_2"), "3");
        assert_eq!(collide_tbl.get_by_name(RecordId(0), "a_3"), "2");

        // 3. JSONL BOM, empty []/{} -> "", and bounded line length
        let jsonl = "\u{feff}{\"id\":\"j1\",\"tags\":[],\"meta\":{},\"name\":\"Test\"}\n";
        let jtbl = read_jsonl_reader_with_limit(jsonl.as_bytes(), "j", Some("id"), 1024).unwrap();
        assert_eq!(jtbl.len(), 1);
        assert_eq!(jtbl.get_by_name(RecordId(0), "tags"), "");
        assert_eq!(jtbl.get_by_name(RecordId(0), "meta"), "");
        assert_eq!(jtbl.get_by_name(RecordId(0), "name"), "Test");

        let huge_jsonl = format!("{{\"id\":\"1\",\"x\":\"{}\"}}\n", "a".repeat(200));
        let err = read_jsonl_reader_with_limit(huge_jsonl.as_bytes(), "j", Some("id"), 64).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("exceeds maximum size"));

        // 4. CSV field count cap rejects delimiter flood
        let flood = format!("{}\n", ",".repeat(MAX_CSV_FIELDS + 10));
        let err = read_delimited_str(&flood, b',', "flood", None).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("maximum field count"));
    }

    #[test]
    fn multi_file_glob_external_ingest_and_streaming_writers() {
        let tmp = std::env::temp_dir().join(format!("rmatch_io_ext_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let p1 = tmp.join("part_01.csv");
        let p2 = tmp.join("part_02.csv");
        fs::write(&p1, "id,name,iin_bin,dob,phone,city\nr1,Нұрлан Ахметов,,1990-05-14,+7 701 555 12 34,Астана\n")
            .unwrap();
        fs::write(&p2, "id,name,iin_bin,dob,phone,city\nr2,Nurlan Akhmetov,,14.05.1990,87015551234,Astana\n").unwrap();

        let glob_spec = tmp.join("part_*.csv").to_string_lossy().into_owned();
        let paths = expand_input_paths(&glob_spec).expect("expand glob");
        assert_eq!(paths.len(), 2);

        let model = ModelSpec::default_person_kz();
        let store = ingest_paths_to_external(&paths, "multi", &model, Some(&tmp)).expect("external ingest");
        assert_eq!(store.len(), 2);

        let ext = rmatch_core::external::run_external_resolution(
            &store,
            &model,
            &rmatch_core::external::ExternalRunOptions {
                memory_budget_mb: 16,
                spill_dir: Some(tmp.clone()),
                threads: Some(2),
                force_sharded_cluster: false,
            },
        )
        .expect("ext res");
        assert_eq!(ext.clusters.cluster_count(), 1);

        let cl_pq = tmp.join("clusters.parquet");
        let pr_pq = tmp.join("pairs.parquet");
        let gr_pq = tmp.join("golden.parquet");
        write_clusters_external(&cl_pq, &store, &ext.clusters).expect("write clusters pq");
        write_pairs_external(&pr_pq, &store, &ext.scored_pairs).expect("write pairs pq");
        write_golden_records_external(&gr_pq, &store, &ext.clusters, &model.survivorship).expect("write golden pq");

        assert_eq!(read_parquet_file(&cl_pq, "cl", None).unwrap().len(), 2);
        assert_eq!(read_parquet_file(&pr_pq, "pr", None).unwrap().len(), 1);
        assert_eq!(read_parquet_file(&gr_pq, "gr", None).unwrap().len(), 1);

        drop(ext);
        drop(store);

        // Verify sparse JSONL columns missing on line 1 are discovered and ingested into ExternalRecordStore
        let sparse_jsonl = tmp.join("sparse.jsonl");
        fs::write(
            &sparse_jsonl,
            "{\"id\":\"s1\",\"name\":\"Нұрлан Ахметов\"}\n{\"id\":\"s2\",\"name\":\"Nurlan Akhmetov\",\"phone\":\"+7 701 555 12 34\",\"city\":\"Astana\"}\n",
        )
        .unwrap();
        let sparse_store = ingest_paths_to_external(&[sparse_jsonl], "sparse", &model, Some(&tmp)).unwrap();
        assert_eq!(sparse_store.len(), 2);
        let phone_ci = sparse_store.column_index("phone").expect("sparse JSONL 'phone' column must be preserved");
        assert_eq!(sparse_store.raw(RecordId(0), phone_ci), "");
        assert_eq!(sparse_store.raw(RecordId(1), phone_ci), "+7 701 555 12 34");
        drop(sparse_store);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn arrow_decimal_list_multisegment_glob_golden_collision_and_jsonl_rec_id() {
        use arrow_array::builder::{ListBuilder, StringBuilder};

        // 1. Arrow Decimal128 + ListArray (JSON-encoded for AliasKzRuLat)
        let dec = Decimal128Array::from(vec![Some(12_345_i128), None]).with_precision_and_scale(10, 2).unwrap();
        let mut list_b = ListBuilder::new(StringBuilder::new());
        list_b.values().append_value("Нұрлан");
        list_b.values().append_value("Nurlan");
        list_b.append(true);
        list_b.append(true); // empty list -> ""
        let list_arr = list_b.finish();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("amount", dec.data_type().clone(), true),
            Field::new("aliases", list_arr.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from(vec!["d1", "d2"])), Arc::new(dec), Arc::new(list_arr)],
        )
        .unwrap();
        let mut tbl = RecordTable::new(Vec::new());
        let src = tbl.intern_source("arrow");
        append_record_batch(&mut tbl, &batch, src, "arrow", Some("id")).unwrap();
        assert_eq!(tbl.get_by_name(RecordId(0), "amount"), "123.45");
        assert_eq!(tbl.get_by_name(RecordId(1), "amount"), "");
        assert_eq!(tbl.get_by_name(RecordId(0), "aliases"), "[\"Нұрлан\",\"Nurlan\"]");
        assert_eq!(tbl.get_by_name(RecordId(1), "aliases"), "");

        // 2. Multi-segment directory glob (`sub_*/part_*.csv`) + schema union + all-empty CSV header rejection
        let tmp = std::env::temp_dir().join(format!("rmatch_io_glob_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("sub_a")).unwrap();
        fs::create_dir_all(tmp.join("sub_b")).unwrap();
        fs::write(tmp.join("sub_a/part_1.csv"), "id,name\n1,Alice\n").unwrap();
        fs::write(tmp.join("sub_b/part_2.csv"), "id,name,phone\n2,Bob,+77010001122\n").unwrap();
        fs::write(tmp.join("empty_hdr.csv"), ",,\n1,2,3\n").unwrap();

        let multi_glob = format!("{}/sub_*/part_*.csv", tmp.to_string_lossy().replace('\\', "/"));
        let paths = expand_input_paths(&multi_glob).expect("multi-segment glob");
        assert_eq!(paths.len(), 2);
        let union_cols = peek_union_schema_columns(&paths).unwrap();
        assert_eq!(union_cols, vec!["id", "name", "phone"]);
        assert!(peek_schema_columns(&tmp.join("empty_hdr.csv")).is_err());

        // 3. Golden record Parquet & CSV disambiguate colliding `cluster_id`/`confidence` attribute names
        let pq_gold = tmp.join("collide.parquet");
        let csv_gold = tmp.join("collide.csv");
        let golden = vec![GoldenRecord {
            cluster_id: 7,
            member_count: 2,
            member_ids: vec!["1".into(), "2".into()],
            confidence: 0.99,
            fields: [("cluster_id".into(), "orig_cid".into()), ("confidence".into(), "high".into())]
                .into_iter()
                .collect(),
            lineage: std::collections::BTreeMap::new(),
        }];
        let cols = vec!["cluster_id".into(), "confidence".into()];
        write_golden_records(&pq_gold, &cols, &golden).expect("golden parquet collision");
        write_golden_records(&csv_gold, &cols, &golden).expect("golden csv collision");
        let pq_back = read_parquet_file(&pq_gold, "g", None).unwrap();
        assert_eq!(pq_back.get_by_name(RecordId(0), "cluster_id"), "7");
        assert_eq!(pq_back.get_by_name(RecordId(0), "attr_cluster_id"), "orig_cid");
        assert_eq!(pq_back.get_by_name(RecordId(0), "attr_confidence"), "high");
        let csv_back = read_table(&csv_gold, "g", None).unwrap();
        assert_eq!(csv_back.get_by_name(RecordId(0), "attr_cluster_id"), "orig_cid");

        // 4. Case-insensitive + rec_id JSONL key resolution parity
        let jsonl = "{\"REC_ID\":\"k100\",\"name\":\"Test\"}\n{\"ID\":\"k200\",\"name\":\"Test2\"}\n";
        let jtbl = read_jsonl_reader_with_limit(jsonl.as_bytes(), "j", None, 4096).unwrap();
        assert_eq!(jtbl.record_key(RecordId(0)), "k100");
        assert_eq!(jtbl.record_key(RecordId(1)), "k200");

        let _ = fs::remove_dir_all(&tmp);
    }
}
