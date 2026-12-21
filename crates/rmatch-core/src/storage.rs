//! Compact columnar record storage (`RecordId(u32)` + contiguous UTF-8 string blobs).

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Dense 0-based record identifier (`0..record_count`, supporting up to 4.29B records).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct RecordId(pub u32);

impl RecordId {
    #[must_use]
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for RecordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Dense 0-based resolved entity cluster identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct ClusterId(pub u32);

impl ClusterId {
    #[must_use]
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for ClusterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Compact source dataset identifier (`0` = primary/left dataset, `1` = right dataset, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct SourceId(pub u16);

/// Contiguous UTF-8 column storing `N` variable-length strings in a single byte buffer plus `N + 1` offsets.
///
/// Empty/missing values occupy 0 bytes in `blob` and are represented by `offsets[i] == offsets[i + 1]`.
#[derive(Debug, Clone)]
pub struct StringColumn {
    blob: Vec<u8>,
    offsets: Vec<u64>,
}

impl Default for StringColumn {
    fn default() -> Self {
        Self::new()
    }
}

impl StringColumn {
    #[must_use]
    pub fn new() -> Self {
        Self { blob: Vec::new(), offsets: vec![0] }
    }

    #[must_use]
    pub fn with_capacity(rows: usize, avg_bytes: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self { blob: Vec::with_capacity(rows.saturating_mul(avg_bytes)), offsets }
    }

    #[inline]
    pub fn push(&mut self, value: &str) {
        let trimmed = value.trim();
        self.blob.extend_from_slice(trimmed.as_bytes());
        self.offsets.push(self.blob.len() as u64);
    }

    #[inline]
    pub fn push_raw(&mut self, value: &str) {
        self.blob.extend_from_slice(value.as_bytes());
        self.offsets.push(self.blob.len() as u64);
    }

    #[inline]
    pub fn push_empty(&mut self) {
        self.offsets.push(self.blob.len() as u64);
    }

    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the UTF-8 string stored at row `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rmatch_core::storage::StringColumn;
    ///
    /// let mut col = StringColumn::new();
    /// col.push("  Astana  ");
    /// col.push_empty();
    /// assert_eq!(col.get(0), "Astana");
    /// assert_eq!(col.get(1), "");
    /// ```
    #[must_use]
    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "in-memory blob offsets always fit within usize")]
    pub fn get(&self, idx: usize) -> &str {
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        // SAFETY: only valid UTF-8 `&str` bytes are appended to `self.blob`.
        unsafe { std::str::from_utf8_unchecked(&self.blob[start..end]) }
    }

    #[must_use]
    #[inline]
    pub fn raw_parts(&self) -> (&[u8], &[u64]) {
        (&self.blob, &self.offsets)
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.blob.len() + self.offsets.len() * std::mem::size_of::<u64>()
    }

    /// Concatenate multiple contiguous [`StringColumn`] chunks in order with a single allocation.
    #[must_use]
    pub fn concat(parts: Vec<Self>) -> Self {
        let total_rows: usize = parts.iter().map(Self::len).sum();
        let total_bytes: usize = parts.iter().map(|p| p.blob.len()).sum();
        let mut blob = Vec::with_capacity(total_bytes);
        let mut offsets = Vec::with_capacity(total_rows + 1);
        offsets.push(0);
        for part in parts {
            let base = blob.len() as u64;
            blob.extend_from_slice(&part.blob);
            for &off in part.offsets.iter().skip(1) {
                offsets.push(base + off);
            }
        }
        Self { blob, offsets }
    }
}

/// Compact columnar table holding input records from one or more sources.
#[derive(Debug, Clone)]
pub struct RecordTable {
    column_names: Vec<String>,
    col_lookup: HashMap<String, usize>,
    columns: Vec<StringColumn>,
    record_keys: StringColumn,
    source_ids: Vec<SourceId>,
    source_names: Vec<String>,
    vector_cols: HashMap<String, crate::vector::VectorColumn>,
}

impl RecordTable {
    /// Create a new empty table with the given schema column names.
    #[must_use]
    pub fn new(column_names: Vec<String>) -> Self {
        let mut col_lookup = HashMap::with_capacity(column_names.len());
        let mut columns = Vec::with_capacity(column_names.len());
        for (idx, name) in column_names.iter().enumerate() {
            col_lookup.insert(name.clone(), idx);
            columns.push(StringColumn::new());
        }
        Self {
            column_names,
            col_lookup,
            columns,
            record_keys: StringColumn::new(),
            source_ids: Vec::new(),
            source_names: Vec::new(),
            vector_cols: HashMap::new(),
        }
    }

    /// Create a new table pre-sized for `expected_rows`.
    #[must_use]
    pub fn with_capacity(column_names: Vec<String>, expected_rows: usize) -> Self {
        let mut col_lookup = HashMap::with_capacity(column_names.len());
        let mut columns = Vec::with_capacity(column_names.len());
        for (idx, name) in column_names.iter().enumerate() {
            col_lookup.insert(name.clone(), idx);
            columns.push(StringColumn::with_capacity(expected_rows, 16));
        }
        Self {
            column_names,
            col_lookup,
            columns,
            record_keys: StringColumn::with_capacity(expected_rows, 12),
            source_ids: Vec::with_capacity(expected_rows),
            source_names: Vec::new(),
            vector_cols: HashMap::new(),
        }
    }

    /// Register or look up a source dataset name and return its [`SourceId`].
    ///
    /// # Panics
    /// Panics if more than `u16::MAX` distinct source names are registered.
    #[expect(clippy::cast_possible_truncation, reason = "source_names length is asserted to stay below u16::MAX")]
    pub fn intern_source(&mut self, name: &str) -> SourceId {
        if let Some(pos) = self.source_names.iter().position(|s| s == name) {
            return SourceId(pos as u16);
        }
        assert!(
            self.source_names.len() < u16::MAX as usize,
            "RecordTable supports at most {} distinct sources",
            u16::MAX
        );
        let id = SourceId(self.source_names.len() as u16);
        self.source_names.push(name.to_string());
        id
    }

    /// Ensure a column exists, backfilling empty strings for already-inserted rows if new.
    pub fn ensure_column(&mut self, name: &str) -> usize {
        if let Some(&idx) = self.col_lookup.get(name) {
            return idx;
        }
        let idx = self.column_names.len();
        self.column_names.push(name.to_string());
        self.col_lookup.insert(name.to_string(), idx);
        let mut col = StringColumn::with_capacity(self.len(), 0);
        for _ in 0..self.len() {
            col.push_empty();
        }
        self.columns.push(col);
        idx
    }

    /// Append one record with values ordered parallel to [`RecordTable::column_names`].
    #[expect(clippy::cast_possible_truncation, reason = "RecordTable supports up to u32::MAX dense RecordId rows")]
    pub fn push_row(&mut self, key: &str, source: SourceId, values: &[&str]) -> RecordId {
        let id = RecordId(self.source_ids.len() as u32);
        if key.trim().is_empty() {
            let fallback = format!("rec_{}", id.0);
            self.record_keys.push_raw(&fallback);
        } else {
            self.record_keys.push(key);
        }
        self.source_ids.push(source);
        for (i, col) in self.columns.iter_mut().enumerate() {
            if let Some(v) = values.get(i) {
                col.push(v);
            } else {
                col.push_empty();
            }
        }
        id
    }

    /// Append one record from a key-value map. Unknown columns are ignored unless `extend_schema` is true.
    #[expect(clippy::cast_possible_truncation, reason = "RecordTable supports up to u32::MAX dense RecordId rows")]
    pub fn push_map(
        &mut self,
        key: &str,
        source: SourceId,
        fields: &HashMap<String, String>,
        extend_schema: bool,
    ) -> RecordId {
        if extend_schema {
            let mut new_cols: Vec<String> =
                fields.keys().filter(|k| !self.col_lookup.contains_key(k.as_str())).cloned().collect();
            new_cols.sort();
            for c in new_cols {
                self.ensure_column(&c);
            }
        }
        let id = RecordId(self.source_ids.len() as u32);
        if key.trim().is_empty() {
            let fallback = format!("rec_{}", id.0);
            self.record_keys.push_raw(&fallback);
        } else {
            self.record_keys.push(key);
        }
        self.source_ids.push(source);
        for (name, col) in self.column_names.iter().zip(self.columns.iter_mut()) {
            if let Some(val) = fields.get(name) {
                col.push(val);
            } else {
                col.push_empty();
            }
        }
        id
    }

    /// Append all rows from another [`RecordTable`], assigning `source_name` to the appended rows.
    #[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
    pub fn append_table(&mut self, other: &RecordTable, source_name: &str) {
        let src = self.intern_source(source_name);
        let mut col_map = Vec::with_capacity(other.column_names.len());
        for name in &other.column_names {
            col_map.push(self.ensure_column(name));
        }
        let n_cols = self.column_names.len();
        let mut row_buf: Vec<&str> = vec![""; n_cols];
        for r in 0..other.len() {
            row_buf.fill("");
            for (other_col_idx, &self_col_idx) in col_map.iter().enumerate() {
                row_buf[self_col_idx] = other.columns[other_col_idx].get(r);
            }
            let key = other.record_key(RecordId(r as u32));
            self.push_row(key, src, &row_buf);
        }
    }

    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.source_ids.len()
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.source_ids.is_empty()
    }

    #[must_use]
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    #[must_use]
    #[inline]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.col_lookup.get(name).copied()
    }

    #[must_use]
    #[inline]
    pub fn column(&self, idx: usize) -> &StringColumn {
        &self.columns[idx]
    }

    #[must_use]
    #[inline]
    pub fn get(&self, rec: RecordId, col_idx: usize) -> &str {
        self.columns[col_idx].get(rec.as_usize())
    }

    #[must_use]
    #[inline]
    pub fn get_by_name(&self, rec: RecordId, col_name: &str) -> &str {
        self.col_lookup.get(col_name).map_or("", |&idx| self.columns[idx].get(rec.as_usize()))
    }

    #[must_use]
    #[inline]
    pub fn record_key(&self, rec: RecordId) -> &str {
        self.record_keys.get(rec.as_usize())
    }

    #[must_use]
    #[inline]
    pub fn record_keys_col(&self) -> &StringColumn {
        &self.record_keys
    }

    #[must_use]
    #[inline]
    pub fn source_id(&self, rec: RecordId) -> SourceId {
        self.source_ids[rec.as_usize()]
    }

    #[must_use]
    #[inline]
    pub fn source_ids(&self) -> &[SourceId] {
        &self.source_ids
    }

    #[must_use]
    pub fn source_names(&self) -> &[String] {
        &self.source_names
    }

    #[must_use]
    pub fn source_name(&self, id: SourceId) -> &str {
        self.source_names.get(id.0 as usize).map_or("default", String::as_str)
    }

    /// Materialize one row as a `HashMap<String, String>` (used for explanations, reports, and golden records).
    #[must_use]
    pub fn row_map(&self, rec: RecordId) -> HashMap<String, String> {
        let mut map = HashMap::with_capacity(self.column_names.len());
        for (idx, name) in self.column_names.iter().enumerate() {
            let val = self.columns[idx].get(rec.as_usize());
            if !val.is_empty() {
                map.insert(name.clone(), val.to_string());
            }
        }
        map
    }

    /// Count non-empty columns in a record (used by `MostComplete` survivorship).
    #[must_use]
    pub fn non_empty_count(&self, rec: RecordId) -> usize {
        self.columns.iter().filter(|c| !c.get(rec.as_usize()).is_empty()).count()
    }

    /// Attach or replace a pre-normalized dense embedding [`crate::vector::VectorColumn`] for `name`.
    pub fn set_vector_column(&mut self, name: String, col: crate::vector::VectorColumn) {
        self.vector_cols.insert(name, col);
    }

    /// Look up a pre-normalized dense embedding column by name.
    #[must_use]
    pub fn vector_column(&self, name: &str) -> Option<&crate::vector::VectorColumn> {
        self.vector_cols.get(name)
    }

    /// Return all attached dense embedding columns.
    #[must_use]
    pub fn vector_columns(&self) -> &HashMap<String, crate::vector::VectorColumn> {
        &self.vector_cols
    }

    /// Estimated heap bytes occupied by this table.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let cols: usize = self.columns.iter().map(StringColumn::heap_bytes).sum();
        let vecs: usize = self
            .vector_cols
            .values()
            .map(|v| std::mem::size_of_val(v.raw_values()) + std::mem::size_of_val(v.raw_valid_bits()))
            .sum();
        cols + vecs + self.record_keys.heap_bytes() + self.source_ids.len() * std::mem::size_of::<SourceId>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_column_default_maintains_offset_invariant() {
        let mut col = StringColumn::default();
        assert!(col.is_empty());
        assert_eq!(col.len(), 0);
        assert_eq!(col.raw_parts(), (&[][..], &[0u64][..]));

        col.push("  alpha  ");
        col.push_empty();
        col.push_raw(" beta ");
        assert_eq!(col.len(), 3);
        assert_eq!(col.get(0), "alpha");
        assert_eq!(col.get(1), "");
        assert_eq!(col.get(2), " beta ");
    }
}
