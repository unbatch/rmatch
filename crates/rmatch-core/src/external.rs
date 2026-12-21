//! Billion-row disk-backed external-memory Entity Resolution pipeline (`--external`).
//!
//! Designed to resolve 100M–1B+ records on a single bounded-RAM host (e.g. 16–64 GiB RAM) with
//! zero full-table heap allocations:
//! - [`ExternalRecordStore`]: mmap'd flat columnar temp files (raw columns, pre-normalized
//!   comparison columns, 1-bit `valid_iin` bitsets, record keys, source IDs) with `MADV_RANDOM`.
//! - Billion-row-safe canonical pass deduplication: recomputes prior `Equi` / `MinHashLsh` keys
//!   on-the-fly from mmap'd columns (storing only the tiny set of skewed keys), and uses a
//!   file-backed demand-paged `u32` rank mmap for prior `SortedNeighborhood` passes.
//! - Adaptive hash-partitioned spill (up to 1024 partitions with bounded 128 open FDs) + external
//!   k-way merge-sort for `SortedNeighborhood` + bounded-RAM multi-threaded partition scoring.
//! - Disk-backed `ExternalScoredPairs` stream (20 bytes/pair) + file-backed Afforest WCC (`4*N`
//!   mmap'd parent array) + parallel local Anti-Chaining Correlation Clustering.
//! - Streaming Golden Record survivorship & true streaming `RMATCH01` writer (zero giant `Vec<u8>`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use memmap2::{Mmap, MmapMut};
use serde::{Deserialize, Serialize};

use crate::blocking::{
    BlockingStats, PassBlockStats, SpillPartitions, choose_partition_count, minhash_band_hashes, read_snm_entry,
    reduce_snm_runs, slice_key_part, strip_stop_tokens,
};
use crate::cluster::{
    ClusterConfig, ClusterSummary, ConflictKeyGroups, GoldenRecord, SourceLookup, compute_refined_cluster_confidences,
    refine_multi_components_ext,
};
use crate::hash::{FNV1A_64_OFFSET, FastMap, FastSet, fnv1a_64, fnv1a_64_update, splitmix64};
use crate::index::{
    BLOCK_FENCE_STRIDE, IndexMetadata, ModelSectionPayload, SectionKind, StreamingRmatchWriter,
    encode_empty_legacy_tf_header,
};
use crate::model::{BlockingField, BlockingRule, ComparatorKind, LinkMode, ModelSpec, SurvivorshipStrategy};
use crate::normalize::{NormalizeMode, normalize_value_cow};
use crate::region::{Pod, Region};
use crate::scoring::{
    CompiledScorer, ScoredPair, SwapColRef, TfColRef, compute_tf_adjustment_log2_ref, evaluate_comparison_ext,
    log2_odds_to_prob,
};
use crate::storage::{ClusterId, RecordId, SourceId};

static EXT_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temporary work directory guard. Always place as the LAST field of structs holding `Mmap`s
/// into this directory so all mappings close before `remove_dir_all` runs (critical on Windows).
#[derive(Debug)]
pub struct TempWorkDir {
    pub path: PathBuf,
}

impl TempWorkDir {
    /// Create a unique temporary working directory under `base_dir` (or the OS temp directory).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if creating the directory fails.
    pub fn create(prefix: &str, base_dir: Option<&Path>) -> io::Result<Arc<Self>> {
        let seq = EXT_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = base_dir.map_or_else(std::env::temp_dir, Path::to_path_buf);
        let path = root.join(format!("rmatch_{prefix}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Arc::new(Self { path }))
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct DiskStringColumnWriter {
    blob_path: PathBuf,
    off_path: PathBuf,
    blob: BufWriter<File>,
    off: BufWriter<File>,
    byte_pos: u64,
    len: usize,
}

impl DiskStringColumnWriter {
    fn create(dir: &Path, stem: &str) -> io::Result<Self> {
        let blob_path = dir.join(format!("{stem}.blob"));
        let off_path = dir.join(format!("{stem}.off"));
        let blob = BufWriter::with_capacity(64 * 1024, File::create(&blob_path)?);
        let mut off = BufWriter::with_capacity(64 * 1024, File::create(&off_path)?);
        off.write_all(&0u64.to_le_bytes())?;
        Ok(Self { blob_path, off_path, blob, off, byte_pos: 0, len: 0 })
    }

    #[inline]
    fn push(&mut self, value: &str) -> io::Result<()> {
        let trimmed = value.trim();
        self.push_raw(trimmed)
    }

    #[inline]
    fn push_raw(&mut self, value: &str) -> io::Result<()> {
        if !value.is_empty() {
            self.blob.write_all(value.as_bytes())?;
            self.byte_pos += value.len() as u64;
        }
        self.off.write_all(&self.byte_pos.to_le_bytes())?;
        self.len += 1;
        Ok(())
    }

    #[inline]
    fn push_empty(&mut self) -> io::Result<()> {
        self.off.write_all(&self.byte_pos.to_le_bytes())?;
        self.len += 1;
        Ok(())
    }

    fn finish(mut self) -> io::Result<DiskStringColumn> {
        self.blob.flush()?;
        self.off.flush()?;
        drop(self.blob);
        drop(self.off);
        DiskStringColumn::open(self.blob_path, self.off_path, self.len, self.byte_pos)
    }
}

/// Read-only mmap'd flat UTF-8 string column on disk (`blob` + `u64` offsets, `MADV_RANDOM`).
#[derive(Debug)]
pub struct DiskStringColumn {
    blob: Region<u8>,
    off: Region<u64>,
    blob_path: PathBuf,
    off_path: PathBuf,
    len: usize,
    byte_len: u64,
}

impl DiskStringColumn {
    fn open(blob_path: PathBuf, off_path: PathBuf, len: usize, byte_len: u64) -> io::Result<Self> {
        let blob_len = usize::try_from(byte_len).map_err(|_| {
            io::Error::new(ErrorKind::InvalidData, "DiskStringColumn blob_len exceeds addressable memory")
        })?;
        let off_len = len
            .checked_add(1)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "DiskStringColumn offset count overflow"))?;
        let blob = map_region_file::<u8>(&blob_path, blob_len)?;
        let off = map_region_file::<u64>(&off_path, off_len)?;
        blob.advise_random();
        off.advise_random();
        Ok(Self { blob, off, blob_path, off_path, len, byte_len })
    }

    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Return the UTF-8 string stored at row `idx`, validating offset bounds and UTF-8 encoding.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if `idx >= self.len()`, if the mapped offset bounds
    /// overflow `usize` or are out of range/inverted, or if the backing spill file contains
    /// invalid UTF-8 bytes.
    #[inline]
    pub fn try_get(&self, idx: usize) -> io::Result<&str> {
        let (Some(&raw_s), Some(&raw_e)) = (self.off.get(idx), idx.checked_add(1).and_then(|i| self.off.get(i))) else {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("DiskStringColumn index {idx} out of bounds (len={})", self.len),
            ));
        };
        let s = usize::try_from(raw_s).map_err(|_| {
            io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "corrupted spill file {}: start offset {raw_s} exceeds usize::MAX at row {idx}",
                    self.off_path.display()
                ),
            )
        })?;
        let e = usize::try_from(raw_e).map_err(|_| {
            io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "corrupted spill file {}: end offset {raw_e} exceeds usize::MAX at row {idx}",
                    self.off_path.display()
                ),
            )
        })?;
        let bytes = self.blob.get(s..e).ok_or_else(|| {
            io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "corrupted spill file {}: offset range {s}..{e} out of bounds (blob_len={}) at row {idx}",
                    self.blob_path.display(),
                    self.blob.len(),
                ),
            )
        })?;
        std::str::from_utf8(bytes).map_err(|err| {
            io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "corrupted spill file {}: invalid UTF-8 at row {idx} (bytes {s}..{e}): {err}",
                    self.blob_path.display(),
                ),
            )
        })
    }

    /// Return the UTF-8 string stored at row `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.len()`, if the mapped offset bounds are out of range or inverted,
    /// or if the backing spill file contains invalid UTF-8 bytes. For a non-panicking version,
    /// use [`DiskStringColumn::try_get`].
    #[must_use]
    #[inline]
    pub fn get(&self, idx: usize) -> &str {
        let res = self.try_get(idx);
        if let Err(err) = &res {
            assert!(res.is_ok(), "{err}");
        }
        res.unwrap_or("")
    }

    #[must_use]
    pub fn blob_path(&self) -> &Path {
        &self.blob_path
    }

    #[must_use]
    pub fn off_path(&self) -> &Path {
        &self.off_path
    }
}

fn map_region_file<T: Pod>(path: &Path, elem_len: usize) -> io::Result<Region<T>> {
    if elem_len == 0 {
        return Ok(Region::empty());
    }
    let file = File::open(path)?;
    // SAFETY: temp files written by `ExternalRecordStoreBuilder` are immutable once finalized.
    let mmap = unsafe { Mmap::map(&file)? };
    Region::from_mmap(Arc::new(mmap), 0, elem_len).ok_or_else(|| {
        io::Error::new(ErrorKind::InvalidData, format!("failed to map {} ({elem_len} elems)", path.display()))
    })
}

/// Streaming disk-backed columnar record store builder (O(1) RAM regardless of row count).
pub struct ExternalRecordStoreBuilder {
    column_names: Vec<String>,
    col_lookup: HashMap<String, usize>,
    source_names: Vec<String>,
    comp_specs: Vec<(String, NormalizeMode, ComparatorKind, Option<usize>)>,
    swap_refs: Vec<SwapColRef>,
    extra_swap_specs: Vec<(String, NormalizeMode, Option<usize>)>,

    record_keys: DiskStringColumnWriter,
    source_ids_path: PathBuf,
    source_ids: BufWriter<File>,
    raw_cols: Vec<DiskStringColumnWriter>,
    norm_cols: Vec<DiskStringColumnWriter>,
    extra_swap_cols: Vec<DiskStringColumnWriter>,
    /// 1-bit per record validity bitsets for `ComparatorKind::IinBin` comparisons (streamed in `u64` words).
    valid_iin_paths: Vec<Option<PathBuf>>,
    valid_iin_writers: Vec<Option<BufWriter<File>>>,
    valid_iin_cur_words: Vec<u64>,
    len: usize,
    // MUST BE LAST FIELD so all open file writers drop BEFORE TempWorkDir::drop deletes files on Windows!
    work_dir: Arc<TempWorkDir>,
}

impl std::fmt::Debug for ExternalRecordStoreBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalRecordStoreBuilder")
            .field("len", &self.len)
            .field("columns", &self.column_names.len())
            .finish_non_exhaustive()
    }
}

impl ExternalRecordStoreBuilder {
    /// Create a new streaming external-memory store for `column_names` and `model`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if `model` fails validation, or an I/O error if creating
    /// the temporary work directory or column spill files fails.
    pub fn create(column_names: Vec<String>, model: &ModelSpec, spill_dir: Option<&Path>) -> io::Result<Self> {
        model.validate()?;
        let work_dir = TempWorkDir::create("extstore", spill_dir)?;
        let mut col_lookup = HashMap::with_capacity(column_names.len());
        let mut raw_cols = Vec::with_capacity(column_names.len());
        for (i, name) in column_names.iter().enumerate() {
            col_lookup.insert(name.clone(), i);
            raw_cols.push(DiskStringColumnWriter::create(&work_dir.path, &format!("raw_{i}"))?);
        }

        let record_keys = DiskStringColumnWriter::create(&work_dir.path, "record_keys")?;
        let source_ids_path = work_dir.path.join("source_ids.bin");
        let source_ids = BufWriter::with_capacity(64 * 1024, File::create(&source_ids_path)?);

        let mut comp_specs = Vec::with_capacity(model.comparisons.len());
        let mut norm_cols = Vec::with_capacity(model.comparisons.len());
        let mut valid_iin_paths = Vec::with_capacity(model.comparisons.len());
        let mut valid_iin_writers = Vec::with_capacity(model.comparisons.len());
        let mut valid_iin_cur_words = Vec::with_capacity(model.comparisons.len());

        for (c_idx, rule) in model.comparisons.iter().enumerate() {
            let raw_ci = col_lookup.get(&rule.column).copied();
            comp_specs.push((rule.column.clone(), rule.normalizer, rule.comparator, raw_ci));
            norm_cols.push(DiskStringColumnWriter::create(&work_dir.path, &format!("norm_{c_idx}"))?);
            if rule.comparator.validated_id_kind().is_some() {
                let p = work_dir.path.join(format!("valid_iin_{c_idx}.bits"));
                valid_iin_writers.push(Some(BufWriter::with_capacity(16 * 1024, File::create(&p)?)));
                valid_iin_paths.push(Some(p));
            } else {
                valid_iin_writers.push(None);
                valid_iin_paths.push(None);
            }
            valid_iin_cur_words.push(0u64);
        }

        let mut swap_refs = Vec::with_capacity(model.comparisons.len());
        let mut extra_swap_specs: Vec<(String, NormalizeMode, Option<usize>)> = Vec::new();
        let mut extra_swap_cols: Vec<DiskStringColumnWriter> = Vec::new();
        for rule in &model.comparisons {
            let Some(ref swap_col) = rule.swap_column else {
                swap_refs.push(SwapColRef::None);
                continue;
            };
            if let Some(pos) = comp_specs.iter().position(|(c, nm, _, _)| c == swap_col && *nm == rule.normalizer) {
                swap_refs.push(SwapColRef::Comp(pos));
            } else if let Some(pos) =
                extra_swap_specs.iter().position(|(c, nm, _)| c == swap_col && *nm == rule.normalizer)
            {
                swap_refs.push(SwapColRef::Extra(pos));
            } else {
                let pos = extra_swap_cols.len();
                let raw_ci = col_lookup.get(swap_col).copied();
                extra_swap_specs.push((swap_col.clone(), rule.normalizer, raw_ci));
                extra_swap_cols.push(DiskStringColumnWriter::create(&work_dir.path, &format!("swap_{pos}"))?);
                swap_refs.push(SwapColRef::Extra(pos));
            }
        }

        Ok(Self {
            work_dir,
            column_names,
            col_lookup,
            source_names: Vec::new(),
            comp_specs,
            swap_refs,
            extra_swap_specs,
            record_keys,
            source_ids_path,
            source_ids,
            raw_cols,
            norm_cols,
            extra_swap_cols,
            valid_iin_paths,
            valid_iin_writers,
            valid_iin_cur_words,
            len: 0,
        })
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
            "ExternalRecordStore supports at most {} distinct sources",
            u16::MAX
        );
        let id = SourceId(self.source_names.len() as u16);
        self.source_names.push(name.to_string());
        id
    }

    #[must_use]
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    #[must_use]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.col_lookup.get(name).copied()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Stream one row directly to disk (normalizes comparison & swap columns inline).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`] if the row count would exceed `u32::MAX - 1`, or an
    /// I/O error if writing to spill files fails.
    #[expect(clippy::cast_possible_truncation, reason = "self.len is checked < u32::MAX immediately above")]
    pub fn push_row(&mut self, key: &str, source: SourceId, values: &[&str]) -> io::Result<RecordId> {
        if self.len >= u32::MAX as usize {
            return Err(io::Error::new(ErrorKind::InvalidInput, "record count exceeds u32::MAX - 1 (4.29B)"));
        }
        let id_u32 = self.len as u32;
        let id = RecordId(id_u32);
        if key.trim().is_empty() {
            let fallback = format!("rec_{id_u32}");
            self.record_keys.push_raw(&fallback)?;
        } else {
            self.record_keys.push(key)?;
        }
        self.source_ids.write_all(&source.0.to_le_bytes())?;

        for (ci, col) in self.raw_cols.iter_mut().enumerate() {
            if let Some(&v) = values.get(ci) {
                col.push(v)?;
            } else {
                col.push_empty()?;
            }
        }

        let bit_pos = self.len & 63;
        for (c_idx, &(_, norm_mode, comparator, raw_ci)) in self.comp_specs.iter().enumerate() {
            let raw = raw_ci.and_then(|ci| values.get(ci).copied()).unwrap_or("");
            if raw.is_empty() {
                self.norm_cols[c_idx].push_empty()?;
            } else {
                let norm = normalize_value_cow(raw, norm_mode);
                if let Some(kind) = comparator.validated_id_kind()
                    && !norm.is_empty()
                    && crate::validators::validate_id(kind, &norm)
                {
                    self.valid_iin_cur_words[c_idx] |= 1u64 << bit_pos;
                }
                self.norm_cols[c_idx].push_raw(&norm)?;
            }
            if bit_pos == 63
                && let Some(ref mut w) = self.valid_iin_writers[c_idx]
            {
                w.write_all(&self.valid_iin_cur_words[c_idx].to_le_bytes())?;
                self.valid_iin_cur_words[c_idx] = 0;
            }
        }

        for (s_idx, &(_, norm_mode, raw_ci)) in self.extra_swap_specs.iter().enumerate() {
            let raw = raw_ci.and_then(|ci| values.get(ci).copied()).unwrap_or("");
            if raw.is_empty() {
                self.extra_swap_cols[s_idx].push_empty()?;
            } else {
                let norm = normalize_value_cow(raw, norm_mode);
                self.extra_swap_cols[s_idx].push_raw(&norm)?;
            }
        }

        self.len += 1;
        Ok(id)
    }

    /// Flush all buffered disk columns and return a read-only zero-copy mmap'd [`ExternalRecordStore`].
    ///
    /// # Errors
    ///
    /// Returns an I/O error if flushing or memory-mapping any spill file fails.
    pub fn finish(mut self) -> io::Result<ExternalRecordStore> {
        // Flush any partial 64-bit word for IIN validity bitsets
        let n_words = self.len.div_ceil(64);
        if (self.len & 63) != 0 {
            for c_idx in 0..self.valid_iin_writers.len() {
                if let Some(ref mut w) = self.valid_iin_writers[c_idx] {
                    w.write_all(&self.valid_iin_cur_words[c_idx].to_le_bytes())?;
                }
            }
        }
        for w in self.valid_iin_writers.iter_mut().flatten() {
            w.flush()?;
        }
        self.valid_iin_writers.clear();

        self.source_ids.flush()?;
        drop(self.source_ids);

        let record_keys = self.record_keys.finish()?;
        let source_ids = map_region_file::<u16>(&self.source_ids_path, self.len)?;
        source_ids.advise_random();

        let mut raw_cols = Vec::with_capacity(self.raw_cols.len());
        for w in self.raw_cols {
            raw_cols.push(w.finish()?);
        }
        let mut norm_cols = Vec::with_capacity(self.norm_cols.len());
        for w in self.norm_cols {
            norm_cols.push(w.finish()?);
        }
        let mut extra_swap_cols = Vec::with_capacity(self.extra_swap_cols.len());
        for w in self.extra_swap_cols {
            extra_swap_cols.push(w.finish()?);
        }

        let mut valid_iin_bits = Vec::with_capacity(self.valid_iin_paths.len());
        for p_opt in self.valid_iin_paths {
            if let Some(p) = p_opt {
                let reg = map_region_file::<u64>(&p, n_words)?;
                reg.advise_random();
                valid_iin_bits.push(reg);
            } else {
                valid_iin_bits.push(Region::empty());
            }
        }

        let norm_specs: Vec<(String, NormalizeMode)> =
            self.comp_specs.into_iter().map(|(c, nm, _, _)| (c, nm)).collect();

        Ok(ExternalRecordStore {
            len: self.len,
            column_names: self.column_names,
            col_lookup: self.col_lookup,
            source_names: self.source_names,
            norm_specs,
            swap_refs: self.swap_refs,
            record_keys,
            source_ids,
            raw_cols,
            norm_cols,
            extra_swap_cols,
            valid_iin_bits,
            _work_dir: self.work_dir,
        })
    }
}

/// Read-only disk-backed mmap'd record store for billion-row Entity Resolution.
#[derive(Debug)]
pub struct ExternalRecordStore {
    len: usize,
    column_names: Vec<String>,
    col_lookup: HashMap<String, usize>,
    source_names: Vec<String>,
    norm_specs: Vec<(String, NormalizeMode)>,
    swap_refs: Vec<SwapColRef>,
    record_keys: DiskStringColumn,
    source_ids: Region<u16>,
    raw_cols: Vec<DiskStringColumn>,
    norm_cols: Vec<DiskStringColumn>,
    extra_swap_cols: Vec<DiskStringColumn>,
    valid_iin_bits: Vec<Region<u64>>,
    // MUST BE LAST FIELD so all Mmaps drop before temp directory deletion on Windows!
    _work_dir: Arc<TempWorkDir>,
}

impl ExternalRecordStore {
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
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
    pub fn source_names(&self) -> &[String] {
        &self.source_names
    }

    #[must_use]
    #[inline]
    pub fn source_id(&self, rec: RecordId) -> SourceId {
        SourceId(self.source_ids[rec.as_usize()])
    }

    #[must_use]
    pub fn source_name(&self, id: SourceId) -> &str {
        self.source_names.get(id.0 as usize).map_or("default", String::as_str)
    }

    #[must_use]
    #[inline]
    pub fn record_key(&self, rec: RecordId) -> &str {
        self.record_keys.get(rec.as_usize())
    }

    #[must_use]
    #[inline]
    pub fn raw(&self, rec: RecordId, col_idx: usize) -> &str {
        self.raw_cols[col_idx].get(rec.as_usize())
    }

    #[must_use]
    #[inline]
    pub fn norm(&self, comp_idx: usize, rec: RecordId) -> &str {
        self.norm_cols[comp_idx].get(rec.as_usize())
    }

    #[must_use]
    #[inline]
    pub fn is_valid_iin(&self, comp_idx: usize, rec: RecordId) -> Option<bool> {
        let bits = self.valid_iin_bits.get(comp_idx)?;
        if bits.is_empty() {
            return None;
        }
        let idx = rec.as_usize();
        let w = idx >> 6;
        Some(w < bits.len() && (bits[w] & (1u64 << (idx & 63))) != 0)
    }

    #[must_use]
    #[inline]
    pub fn swap(&self, comp_idx: usize, rec: RecordId) -> Option<&str> {
        match self.swap_refs.get(comp_idx).copied().unwrap_or(SwapColRef::None) {
            SwapColRef::None => None,
            SwapColRef::Comp(idx) => Some(self.norm_cols[idx].get(rec.as_usize())),
            SwapColRef::Extra(idx) => Some(self.extra_swap_cols[idx].get(rec.as_usize())),
        }
    }

    #[must_use]
    pub fn find_norm_col(&self, column: &str, normalizer: NormalizeMode) -> Option<usize> {
        self.norm_specs.iter().position(|(c, nm)| c == column && *nm == normalizer)
    }

    #[must_use]
    pub fn non_empty_count(&self, rec: RecordId) -> usize {
        self.raw_cols.iter().filter(|c| !c.get(rec.as_usize()).is_empty()).count()
    }
}

/// Zero-copy POD TF dictionary computed via bounded-RAM radix partitioning.
#[derive(Debug)]
pub struct ExternalTfDict {
    pub col_meta: Vec<u64>,
    pub hashes: Region<u64>,
    pub counts: Region<u32>,
    _work_dir: Option<Arc<TempWorkDir>>,
}

impl ExternalTfDict {
    #[must_use]
    #[inline]
    pub fn tf_col(&self, comp_idx: usize) -> Option<TfColRef<'_>> {
        let meta_end = comp_idx.checked_add(1).and_then(|v| v.checked_mul(3))?;
        if self.col_meta.len() < meta_end {
            return None;
        }
        let base = meta_end - 3;
        let total_non_null = self.col_meta[base];
        let start = usize::try_from(self.col_meta[base + 1]).ok()?;
        let end = usize::try_from(self.col_meta[base + 2]).ok()?;
        if start > end || end > self.hashes.len() || end > self.counts.len() {
            return None;
        }
        Some(TfColRef::Pod { total_non_null, hashes: &self.hashes[start..end], counts: &self.counts[start..end] })
    }

    /// Build a zero-copy POD term-frequency dictionary over `store` within `memory_budget_bytes`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if creating, reading, or memory-mapping TF spill files fails.
    #[expect(clippy::too_many_lines, reason = "external TF builder streams per-column hash partitions to disk")]
    #[expect(clippy::many_single_char_names, reason = "short index variables match standard algorithm notation")]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "record IDs fit in u32, radix buckets fit in usize, and saturated counts fit in u32"
    )]
    pub fn build(
        store: &ExternalRecordStore,
        model: &ModelSpec,
        memory_budget_bytes: usize,
        spill_dir: Option<&Path>,
    ) -> io::Result<Self> {
        let n = store.len();
        let n_comp = model.comparisons.len();
        let work_dir = TempWorkDir::create("exttf", spill_dir)?;
        let hashes_path = work_dir.path.join("tf_hashes.bin");
        let counts_path = work_dir.path.join("tf_counts.bin");
        let mut h_writer = BufWriter::with_capacity(64 * 1024, File::create(&hashes_path)?);
        let mut c_writer = BufWriter::with_capacity(64 * 1024, File::create(&counts_path)?);

        let mut col_meta = Vec::with_capacity(n_comp * 3);
        let mut total_entries = 0u64;

        // Threshold for direct in-memory counting vs radix-partitioned disk spill
        let in_mem_cap = (memory_budget_bytes / 32).max(16_384);

        for (c_idx, rule) in model.comparisons.iter().enumerate() {
            let needs_tf = rule.levels.iter().any(|l| l.tf_adjustment);
            let start = total_entries;
            if !needs_tf || n == 0 {
                col_meta.push(0);
                col_meta.push(start);
                col_meta.push(start);
                continue;
            }

            if n <= in_mem_cap {
                let mut counts: FastMap<u64, u32> = FastMap::default();
                let mut total_non_null = 0u64;
                for r in 0..n {
                    let v = store.norm(c_idx, RecordId(r as u32));
                    if !v.is_empty() {
                        total_non_null += 1;
                        let h = fnv1a_64(v.as_bytes());
                        *counts.entry(h).or_insert(0) += 1;
                    }
                }
                let mut entries: Vec<(u64, u32)> = counts.into_iter().filter(|&(_, c)| c > 1).collect();
                entries.sort_unstable();
                for (h, c) in entries {
                    h_writer.write_all(&h.to_le_bytes())?;
                    c_writer.write_all(&c.to_le_bytes())?;
                    total_entries += 1;
                }
                col_meta.push(total_non_null);
                col_meta.push(start);
                col_meta.push(total_entries);
            } else {
                // Top-bit radix partition into `parts` files (<= 128 FDs) with bounded-RAM local
                // pre-aggregation `(hash: u64, count: u32)` so heavily skewed keys never blow up RAM!
                let parts = ((n * 8).div_ceil((memory_budget_bytes / 4).max(65_536)))
                    .clamp(8, 128)
                    .next_power_of_two()
                    .min(128);
                let shift = 64 - parts.trailing_zeros();
                let pdir = TempWorkDir::create("tfpart", spill_dir)?;
                let mut p_paths = Vec::with_capacity(parts);
                let mut p_writers = Vec::with_capacity(parts);
                for p in 0..parts {
                    let pp = pdir.path.join(format!("p_{p:03}.bin"));
                    p_writers.push(BufWriter::with_capacity(16 * 1024, File::create(&pp)?));
                    p_paths.push(pp);
                }
                let mut total_non_null = 0u64;
                let flush_cap = (memory_budget_bytes / 64).clamp(16_384, 262_144);
                let mut local_agg: FastMap<u64, u32> = FastMap::default();
                let flush_agg = |agg: &mut FastMap<u64, u32>, writers: &mut [BufWriter<File>]| -> io::Result<()> {
                    let mut rec = [0u8; 12];
                    for (h, c) in agg.drain() {
                        let bucket = (h >> shift) as usize;
                        rec[0..8].copy_from_slice(&h.to_le_bytes());
                        rec[8..12].copy_from_slice(&c.to_le_bytes());
                        writers[bucket].write_all(&rec)?;
                    }
                    Ok(())
                };
                for r in 0..n {
                    let v = store.norm(c_idx, RecordId(r as u32));
                    if !v.is_empty() {
                        total_non_null += 1;
                        let h = fnv1a_64(v.as_bytes());
                        local_agg.entry(h).and_modify(|c| *c = c.saturating_add(1)).or_insert(1);
                        if local_agg.len() >= flush_cap {
                            flush_agg(&mut local_agg, &mut p_writers)?;
                        }
                    }
                }
                if !local_agg.is_empty() {
                    flush_agg(&mut local_agg, &mut p_writers)?;
                }
                for w in &mut p_writers {
                    w.flush()?;
                }
                drop(p_writers);

                for pp in &p_paths {
                    let f = File::open(pp)?;
                    let byte_len = f.metadata()?.len() as usize;
                    let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(byte_len / 12);
                    let mut r = BufReader::with_capacity(64 * 1024, f);
                    let mut buf = [0u8; 12];
                    loop {
                        match r.read_exact(&mut buf) {
                            Ok(()) => {
                                let h = u64::from_le_bytes([
                                    buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
                                ]);
                                let c = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                                pairs.push((h, c));
                            }
                            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                            Err(e) => return Err(e),
                        }
                    }
                    pairs.sort_unstable_by_key(|&(h, _)| h);
                    let mut i = 0usize;
                    while i < pairs.len() {
                        let key = pairs[i].0;
                        let mut cnt = u64::from(pairs[i].1);
                        let mut j = i + 1;
                        while j < pairs.len() && pairs[j].0 == key {
                            cnt = cnt.saturating_add(u64::from(pairs[j].1));
                            j += 1;
                        }
                        if cnt > 1 {
                            h_writer.write_all(&key.to_le_bytes())?;
                            c_writer.write_all(&(cnt.min(u64::from(u32::MAX)) as u32).to_le_bytes())?;
                            total_entries += 1;
                        }
                        i = j;
                    }
                }
                col_meta.push(total_non_null);
                col_meta.push(start);
                col_meta.push(total_entries);
            }
        }

        h_writer.flush()?;
        c_writer.flush()?;
        drop(h_writer);
        drop(c_writer);

        let hashes = map_region_file::<u64>(&hashes_path, total_entries as usize)?;
        let counts = map_region_file::<u32>(&counts_path, total_entries as usize)?;
        hashes.advise_random();
        counts.advise_random();

        Ok(Self { col_meta, hashes, counts, _work_dir: Some(work_dir) })
    }
}

/// Disk-backed stream of fixed-size 20-byte scored pairs (`left, right, weight, probability, vetoed`).
#[derive(Debug)]
pub struct ExternalScoredPairs {
    path: PathBuf,
    count: u64,
    pub score_histogram: [u64; 10],
    pub veto_count: u64,
    _work_dir: Arc<TempWorkDir>,
}

const SCORED_PAIR_RECORD_BYTES: usize = 20;

fn encode_scored_pair(sp: ScoredPair) -> [u8; SCORED_PAIR_RECORD_BYTES] {
    let mut buf = [0u8; SCORED_PAIR_RECORD_BYTES];
    buf[0..4].copy_from_slice(&sp.left.0.to_le_bytes());
    buf[4..8].copy_from_slice(&sp.right.0.to_le_bytes());
    buf[8..12].copy_from_slice(&sp.weight.to_le_bytes());
    buf[12..16].copy_from_slice(&sp.probability.to_le_bytes());
    buf[16] = u8::from(sp.vetoed);
    buf
}

fn decode_scored_pair(buf: &[u8; SCORED_PAIR_RECORD_BYTES]) -> ScoredPair {
    ScoredPair {
        left: RecordId(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])),
        right: RecordId(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]])),
        weight: f32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        probability: f32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
        vetoed: buf[16] != 0,
    }
}

impl ExternalScoredPairs {
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.count
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Stream all scored pairs from disk invoking `f(pair)` in O(1) RAM.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if opening or reading the pair stream fails, or propagates any error returned by `f`.
    pub fn for_each<F>(&self, mut f: F) -> io::Result<()>
    where
        F: FnMut(ScoredPair) -> io::Result<()>,
    {
        if self.count == 0 {
            return Ok(());
        }
        let file = File::open(&self.path)?;
        let mut r = BufReader::with_capacity(256 * 1024, file);
        let mut buf = [0u8; SCORED_PAIR_RECORD_BYTES];
        loop {
            match r.read_exact(&mut buf) {
                Ok(()) => f(decode_scored_pair(&buf))?,
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Disk-backed or in-memory cluster assignment result using zero-copy [`Region`]s.
#[derive(Debug)]
pub struct ExternalClusterResult {
    pub record_to_cluster: Region<u32>,
    pub cluster_off: Region<u32>,
    pub cluster_members: Region<u32>,
    pub cluster_confidence: Region<f32>,
    pub summary: ClusterSummary,
    // MUST BE LAST so Mmaps unmap before temp directory removal!
    _work_dir: Option<Arc<TempWorkDir>>,
}

impl ExternalClusterResult {
    #[must_use]
    #[inline]
    pub fn cluster_count(&self) -> usize {
        self.cluster_confidence.len()
    }

    #[must_use]
    #[inline]
    pub fn members_of(&self, cid: ClusterId) -> &[u32] {
        let s = self.cluster_off[cid.as_usize()] as usize;
        let e = self.cluster_off[cid.as_usize() + 1] as usize;
        &self.cluster_members[s..e]
    }
}

/// Options controlling the external-memory billion-row resolution pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ExternalRunOptions {
    pub memory_budget_mb: usize,
    pub spill_dir: Option<PathBuf>,
    pub threads: Option<usize>,
    /// Force the 4-pass disk-sharded anti-chaining partitioner regardless of dataset size
    /// (useful for deterministic parity testing on small datasets).
    pub force_sharded_cluster: bool,
}

impl Default for ExternalRunOptions {
    fn default() -> Self {
        Self { memory_budget_mb: 512, spill_dir: None, threads: None, force_sharded_cluster: false }
    }
}

/// Complete disk-backed output of [`run_external_resolution`].
#[derive(Debug)]
pub struct ExternalResolutionOutput {
    pub blocking_stats: BlockingStats,
    pub scored_pairs: ExternalScoredPairs,
    pub clusters: ExternalClusterResult,
    pub tf_dict: ExternalTfDict,
}

#[derive(Clone, Copy)]
enum ExtFieldSource {
    NormCol(usize),
    RawCol(usize, NormalizeMode),
    Missing,
}

fn resolve_ext_field(store: &ExternalRecordStore, column: &str, normalizer: NormalizeMode) -> ExtFieldSource {
    if let Some(ni) = store.find_norm_col(column, normalizer) {
        return ExtFieldSource::NormCol(ni);
    }
    match store.column_index(column) {
        Some(ri) => ExtFieldSource::RawCol(ri, normalizer),
        None => ExtFieldSource::Missing,
    }
}

#[inline]
#[expect(clippy::cast_possible_truncation, reason = "ExternalRecordStore row indices fit in u32 RecordId")]
fn ext_equi_key(
    store: &ExternalRecordStore,
    fields: &[BlockingField],
    sources: &[ExtFieldSource],
    r: usize,
) -> Option<u64> {
    let mut state = FNV1A_64_OFFSET;
    let rec = RecordId(r as u32);
    for (field, &src) in fields.iter().zip(sources.iter()) {
        match src {
            ExtFieldSource::NormCol(ni) => {
                let norm = store.norm(ni, rec);
                if norm.is_empty() {
                    return None;
                }
                let filtered = strip_stop_tokens(norm, &field.stop_tokens);
                if filtered.is_empty() {
                    return None;
                }
                let sliced = slice_key_part(&filtered, field.prefix_len, field.suffix_len);
                if sliced.is_empty() {
                    return None;
                }
                state = fnv1a_64_update(state, sliced.as_bytes());
                state = fnv1a_64_update(state, &[0x1f]);
            }
            ExtFieldSource::RawCol(ri, nm) => {
                let raw = store.raw(rec, ri);
                if raw.is_empty() {
                    return None;
                }
                let norm = normalize_value_cow(raw, nm);
                if norm.is_empty() {
                    return None;
                }
                let filtered = strip_stop_tokens(&norm, &field.stop_tokens);
                if filtered.is_empty() {
                    return None;
                }
                let sliced = slice_key_part(&filtered, field.prefix_len, field.suffix_len);
                if sliced.is_empty() {
                    return None;
                }
                state = fnv1a_64_update(state, sliced.as_bytes());
                state = fnv1a_64_update(state, &[0x1f]);
            }
            ExtFieldSource::Missing => return None,
        }
    }
    Some(if state == 0 { 1 } else { state })
}

/// Billion-row-safe canonical prior-pass descriptor (zero `8*N` heap signature arrays!).
enum ExternalPriorPass {
    Equi {
        fields: Vec<BlockingField>,
        sources: Vec<ExtFieldSource>,
        skewed_keys: FastSet<u64>,
    },
    Snm {
        rank: Region<u32>,
        window: usize,
        _dir: Arc<TempWorkDir>,
    },
    Lsh {
        bands: usize,
        hashes: Region<u64>,
        skewed_keys_per_band: Vec<FastSet<u64>>,
        // MUST BE LAST so Mmap drops before TempWorkDir deletes files on Windows!
        _dir: Arc<TempWorkDir>,
    },
}

impl ExternalPriorPass {
    #[inline]
    fn emitted_pair(&self, store: &ExternalRecordStore, a: RecordId, b: RecordId) -> bool {
        match self {
            Self::Equi { fields, sources, skewed_keys } => {
                let Some(ka) = ext_equi_key(store, fields, sources, a.as_usize()) else {
                    return false;
                };
                if skewed_keys.contains(&ka) {
                    return false;
                }
                ext_equi_key(store, fields, sources, b.as_usize()) == Some(ka)
            }
            Self::Snm { rank, window, .. } => {
                let ra = rank[a.as_usize()];
                let rb = rank[b.as_usize()];
                ra != u32::MAX && rb != u32::MAX && (ra.abs_diff(rb) as usize) <= *window
            }
            Self::Lsh { bands, hashes, skewed_keys_per_band, .. } => {
                if hashes.is_empty() || *bands == 0 {
                    return false;
                }
                let ba = a.as_usize() * *bands;
                let bb = b.as_usize() * *bands;
                for band in 0..*bands {
                    let h = hashes[ba + band];
                    if h != 0 && h == hashes[bb + band] && !skewed_keys_per_band[band].contains(&h) {
                        return true;
                    }
                }
                false
            }
        }
    }
}

#[inline]
fn ext_lsh_hashes(
    store: &ExternalRecordStore,
    src: ExtFieldSource,
    num_hashes: usize,
    bands: usize,
    shingle_k: usize,
    stop_tokens: &[String],
    rec: RecordId,
) -> Vec<u64> {
    match src {
        ExtFieldSource::NormCol(ni) => {
            let f = strip_stop_tokens(store.norm(ni, rec), stop_tokens);
            minhash_band_hashes(&f, num_hashes, bands, shingle_k)
        }
        ExtFieldSource::RawCol(ri, nm) => {
            let norm = normalize_value_cow(store.raw(rec, ri), nm);
            let f = strip_stop_tokens(&norm, stop_tokens);
            minhash_band_hashes(&f, num_hashes, bands, shingle_k)
        }
        ExtFieldSource::Missing => Vec::new(),
    }
}

#[inline]
fn ext_already_emitted(prior: &[ExternalPriorPass], store: &ExternalRecordStore, a: RecordId, b: RecordId) -> bool {
    prior.iter().any(|p| p.emitted_pair(store, a, b))
}

#[inline]
fn ext_link_allowed(store: &ExternalRecordStore, mode: LinkMode, a: RecordId, b: RecordId) -> bool {
    match mode {
        LinkMode::Dedupe => true,
        LinkMode::LinkOnly => store.source_id(a) != store.source_id(b),
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "ScoredPair intentionally stores match weight and probability in compact f32"
)]
fn score_pair_ext_thresholded(
    scorer: &CompiledScorer,
    model: &ModelSpec,
    store: &ExternalRecordStore,
    tf_dict: &ExternalTfDict,
    left: RecordId,
    right: RecordId,
) -> Option<ScoredPair> {
    let mut weight = scorer.prior_log2_odds;
    let mut vetoed = false;

    for (idx, rule) in model.comparisons.iter().enumerate() {
        if !scorer.suffix_has_veto[idx] && weight + scorer.suffix_max_weight[idx] + 1e-9 < scorer.review_log2_odds {
            return None;
        }
        let a = store.norm(idx, left);
        let b = store.norm(idx, right);
        let ev = evaluate_comparison_ext(
            rule,
            a,
            b,
            store.is_valid_iin(idx, left),
            store.is_valid_iin(idx, right),
            store.swap(idx, left),
            store.swap(idx, right),
        );
        if ev.vetoed {
            vetoed = true;
            break;
        }
        if let Some(lv_idx) = ev.level_idx {
            let bf = scorer.base_bf[idx][lv_idx];
            if scorer.has_tf[idx] {
                let (_, tf_adj) = compute_tf_adjustment_log2_ref(&rule.levels[lv_idx], tf_dict.tf_col(idx), a, b);
                weight += bf + tf_adj;
            } else {
                weight += bf;
            }
        }
    }

    if vetoed {
        return Some(ScoredPair { left, right, weight: weight as f32, probability: 0.0, vetoed: true });
    }
    if weight < scorer.review_log2_odds {
        return None;
    }
    let prob = log2_odds_to_prob(weight);
    if (prob as f32) < (model.review_threshold as f32) {
        return None;
    }
    Some(ScoredPair { left, right, weight: weight as f32, probability: prob as f32, vetoed: false })
}

struct ExtPartOut {
    blocks_total: u64,
    blocks_skipped_skew: u64,
    records_dropped_skew: u64,
    pairs_raw: u64,
    pairs_emitted: u64,
    skewed_keys: Vec<u64>,
}

struct PairSink {
    writer: BufWriter<File>,
    count: u64,
    score_histogram: [u64; 10],
    veto_count: u64,
}

impl PairSink {
    fn write_one(&mut self, sp: ScoredPair) -> io::Result<()> {
        self.writer.write_all(&encode_scored_pair(sp))?;
        self.count += 1;
        if sp.vetoed {
            self.veto_count += 1;
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clamped probability * 10.0 is in [0.0, 9.99999] and fits in usize"
            )]
            #[expect(clippy::cast_sign_loss, reason = "probability is clamped to [0.0, 1.0]")]
            let bin = ((sp.probability.clamp(0.0, 1.0) * 10.0).floor() as usize).min(9);
            self.score_histogram[bin] += 1;
        }
        Ok(())
    }

    fn write_batch(&mut self, batch: &[ScoredPair]) -> io::Result<()> {
        for &sp in batch {
            self.write_one(sp)?;
        }
        Ok(())
    }
}

const WORKER_PAIR_FLUSH_BATCH: usize = 8_192;

#[expect(clippy::cast_precision_loss, reason = "skew warning percentages intentionally convert counts to f64")]
fn record_ext_skew_warning(stats: &mut BlockingStats, pass: &PassBlockStats, n: usize) {
    if n >= 20 && pass.records_dropped_skew > 0 {
        let pct = (pass.records_dropped_skew as f64 * 100.0) / n as f64;
        if pct > 5.0 {
            stats.warnings.push(format!(
                "blocking pass '{}' dropped {} records ({pct:.1}% > 5%) across {} skewed blocks",
                pass.pass_name, pass.records_dropped_skew, pass.blocks_skipped_skew
            ));
        }
    }
}

/// Execute the full billion-row external-memory Entity Resolution pipeline over a disk-backed [`ExternalRecordStore`].
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidData`] if `model` fails validation, or an I/O error if spill,
/// external merge-sort, scoring, or clustering disk operations fail.
#[expect(clippy::too_many_lines, reason = "external pipeline coordinates Equi, SNM, and LSH disk-spilled passes")]
#[expect(clippy::many_single_char_names, reason = "short index variables match standard algorithm notation")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "external store row indices, SNM key lengths, and f32 review threshold fit in u32/f32"
)]
pub fn run_external_resolution(
    store: &ExternalRecordStore,
    model: &ModelSpec,
    opts: &ExternalRunOptions,
) -> io::Result<ExternalResolutionOutput> {
    model.validate()?;
    let n = store.len();
    let budget_bytes = opts.memory_budget_mb.max(16).saturating_mul(1024 * 1024);
    let spill_dir = opts.spill_dir.as_deref();
    let threads = opts
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(16))
        .max(1);

    let tf_dict = ExternalTfDict::build(store, model, budget_bytes, spill_dir)?;
    let scorer = CompiledScorer::compile(model);

    let pair_dir = TempWorkDir::create("extpairs", spill_dir)?;
    let pairs_path = pair_dir.path.join("scored_pairs.bin");
    let pair_sink = std::sync::Mutex::new(PairSink {
        writer: BufWriter::with_capacity(256 * 1024, File::create(&pairs_path)?),
        count: 0,
        score_histogram: [0u64; 10],
        veto_count: 0,
    });

    let mut blocking_stats = BlockingStats::default();
    let mut prior_passes: Vec<ExternalPriorPass> = Vec::with_capacity(model.blocking.len());

    if n >= 2 {
        let est_bytes = n.saturating_mul(16).saturating_mul(2);
        let partitions = choose_partition_count(est_bytes, budget_bytes);
        let est_part_bytes = (est_bytes / partitions.max(1)).max(4096);
        let max_concurrent = (budget_bytes / est_part_bytes.saturating_mul(2).max(1)).clamp(1, threads);

        for rule in &model.blocking {
            match rule {
                BlockingRule::Equi { name, fields, max_block_size } => {
                    let sources: Vec<ExtFieldSource> =
                        fields.iter().map(|f| resolve_ext_field(store, &f.column, f.normalizer)).collect();
                    let mut pass_stats = PassBlockStats {
                        pass_name: name.clone(),
                        spilled_to_disk: true,
                        spill_partitions: partitions,
                        ..PassBlockStats::default()
                    };
                    let mut spill = SpillPartitions::create(partitions, spill_dir)?;
                    for r in 0..n {
                        if let Some(h) = ext_equi_key(store, fields, &sources, r) {
                            spill.push(h, r as u32)?;
                        }
                    }
                    spill.flush_all()?;

                    let p_count = spill.partition_count();
                    let next_p = AtomicUsize::new(0);
                    let mut skewed_keys: FastSet<u64> = FastSet::default();
                    let results: Vec<std::sync::Mutex<Option<io::Result<ExtPartOut>>>> =
                        (0..p_count).map(|_| std::sync::Mutex::new(None)).collect();
                    let spill_ref = &spill;
                    let prior_ref = &prior_passes;
                    let scorer_ref = &scorer;
                    let tf_ref = &tf_dict;
                    let sink_ref = &pair_sink;

                    // Process in bounded batches; workers stream scored pairs in 8K-pair (~160 KiB) chunks to disk
                    let batch_size = (max_concurrent * 4).max(16);
                    let mut batch_start = 0usize;
                    while batch_start < p_count {
                        let batch_end = (batch_start + batch_size).min(p_count);
                        next_p.store(batch_start, Ordering::Relaxed);
                        std::thread::scope(|s| {
                            for _ in 0..max_concurrent {
                                let next_ref = &next_p;
                                let res_ref = &results;
                                s.spawn(move || {
                                    let mut local_pairs: Vec<ScoredPair> = Vec::with_capacity(WORKER_PAIR_FLUSH_BATCH);
                                    loop {
                                        let p = next_ref.fetch_add(1, Ordering::Relaxed);
                                        if p >= batch_end {
                                            break;
                                        }
                                        let outcome: io::Result<ExtPartOut> = (|| {
                                            let mut entries = spill_ref.read_partition(p)?;
                                            entries.sort_unstable();
                                            let mut out = ExtPartOut {
                                                blocks_total: 0,
                                                blocks_skipped_skew: 0,
                                                records_dropped_skew: 0,
                                                pairs_raw: 0,
                                                pairs_emitted: 0,
                                                skewed_keys: Vec::new(),
                                            };
                                            let mut i = 0usize;
                                            while i < entries.len() {
                                                let key = entries[i].0;
                                                let mut j = i + 1;
                                                while j < entries.len() && entries[j].0 == key {
                                                    j += 1;
                                                }
                                                let block_len = j - i;
                                                if block_len >= 2 {
                                                    out.blocks_total += 1;
                                                    if block_len > *max_block_size {
                                                        out.blocks_skipped_skew += 1;
                                                        out.records_dropped_skew += block_len as u64;
                                                        out.skewed_keys.push(key);
                                                    } else {
                                                        for a_i in i..j {
                                                            let a = RecordId(entries[a_i].1);
                                                            for &(_, b_raw) in &entries[(a_i + 1)..j] {
                                                                let b = RecordId(b_raw);
                                                                if a == b {
                                                                    continue;
                                                                }
                                                                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                                                                out.pairs_raw += 1;
                                                                if ext_link_allowed(store, model.link_mode, lo, hi)
                                                                    && !ext_already_emitted(prior_ref, store, lo, hi)
                                                                {
                                                                    out.pairs_emitted += 1;
                                                                    if let Some(sp) = score_pair_ext_thresholded(
                                                                        scorer_ref, model, store, tf_ref, lo, hi,
                                                                    ) {
                                                                        local_pairs.push(sp);
                                                                        if local_pairs.len() >= WORKER_PAIR_FLUSH_BATCH
                                                                        {
                                                                            sink_ref
                                                                                .lock()
                                                                                .unwrap_or_else(
                                                                                    std::sync::PoisonError::into_inner,
                                                                                )
                                                                                .write_batch(&local_pairs)?;
                                                                            local_pairs.clear();
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                i = j;
                                            }
                                            if !local_pairs.is_empty() {
                                                sink_ref
                                                    .lock()
                                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                                    .write_batch(&local_pairs)?;
                                                local_pairs.clear();
                                            }
                                            Ok(out)
                                        })(
                                        );
                                        *res_ref[p].lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                                            Some(outcome);
                                    }
                                });
                            }
                        });

                        for slot in &results[batch_start..batch_end] {
                            if let Some(res) = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
                                let out = res?;
                                pass_stats.blocks_total += out.blocks_total;
                                pass_stats.blocks_skipped_skew += out.blocks_skipped_skew;
                                pass_stats.records_dropped_skew += out.records_dropped_skew;
                                pass_stats.pairs_raw += out.pairs_raw;
                                pass_stats.pairs_emitted += out.pairs_emitted;
                                for sk in out.skewed_keys {
                                    skewed_keys.insert(sk);
                                }
                            }
                        }
                        batch_start = batch_end;
                    }

                    blocking_stats.total_pairs_emitted += pass_stats.pairs_emitted;
                    blocking_stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
                    record_ext_skew_warning(&mut blocking_stats, &pass_stats, n);
                    blocking_stats.passes.push(pass_stats);
                    prior_passes.push(ExternalPriorPass::Equi { fields: fields.clone(), sources, skewed_keys });
                }
                BlockingRule::SortedNeighborhood { name, column, normalizer, window, max_block_size, stop_tokens } => {
                    let src = resolve_ext_field(store, column, *normalizer);
                    let snm_dir = TempWorkDir::create("extsnm", spill_dir)?;
                    let rank_path = snm_dir.path.join("rank.bin");
                    let rank_file =
                        OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&rank_path)?;
                    rank_file.set_len((n as u64).saturating_mul(4))?;
                    // SAFETY: exclusive freshly created temp file sized `4 * n`.
                    let mut rank_mmap = unsafe { MmapMut::map_mut(&rank_file)? };
                    // Initialize all ranks to `u32::MAX` (0xFF bytes)
                    rank_mmap.fill(0xFF);

                    let mut pass_stats =
                        PassBlockStats { pass_name: name.clone(), spilled_to_disk: true, ..PassBlockStats::default() };

                    if !matches!(src, ExtFieldSource::Missing) {
                        let run_byte_budget = (budget_bytes / 4).max(32 * 1024);
                        let mut run_paths: Vec<PathBuf> = Vec::new();
                        let mut run_buf: Vec<(String, u32)> = Vec::new();
                        let mut run_bytes = 0usize;

                        let flush_run = |buf: &mut Vec<(String, u32)>, paths: &mut Vec<PathBuf>| -> io::Result<()> {
                            if buf.is_empty() {
                                return Ok(());
                            }
                            buf.sort_unstable();
                            let rp = snm_dir.path.join(format!("run_{:05}.bin", paths.len()));
                            let mut w = BufWriter::with_capacity(64 * 1024, File::create(&rp)?);
                            for (k, rid) in buf.iter() {
                                let kb = k.as_bytes();
                                w.write_all(&(kb.len() as u32).to_le_bytes())?;
                                w.write_all(kb)?;
                                w.write_all(&rid.to_le_bytes())?;
                            }
                            w.flush()?;
                            paths.push(rp);
                            buf.clear();
                            Ok(())
                        };

                        for r in 0..n {
                            let rec = RecordId(r as u32);
                            let key_opt = match src {
                                ExtFieldSource::NormCol(ni) => {
                                    let s = store.norm(ni, rec);
                                    if s.is_empty() {
                                        None
                                    } else {
                                        let f = strip_stop_tokens(s, stop_tokens);
                                        if f.is_empty() { None } else { Some(f.into_owned()) }
                                    }
                                }
                                ExtFieldSource::RawCol(ri, nm) => {
                                    let s = normalize_value_cow(store.raw(rec, ri), nm);
                                    if s.is_empty() {
                                        None
                                    } else {
                                        let f = strip_stop_tokens(&s, stop_tokens);
                                        if f.is_empty() { None } else { Some(f.into_owned()) }
                                    }
                                }
                                ExtFieldSource::Missing => None,
                            };
                            if let Some(k) = key_opt {
                                run_bytes += k.len() + 32;
                                run_buf.push((k, r as u32));
                                if run_bytes >= run_byte_budget {
                                    flush_run(&mut run_buf, &mut run_paths)?;
                                    run_bytes = 0;
                                }
                            }
                        }
                        flush_run(&mut run_buf, &mut run_paths)?;
                        pass_stats.spill_partitions = run_paths.len();

                        run_paths = reduce_snm_runs(&snm_dir.path, run_paths, 128)?;

                        if !run_paths.is_empty() {
                            let mut readers: Vec<BufReader<File>> = Vec::with_capacity(run_paths.len());
                            let mut heap: BinaryHeap<Reverse<(String, u32, usize)>> =
                                BinaryHeap::with_capacity(run_paths.len());
                            for (idx, rp) in run_paths.iter().enumerate() {
                                let mut rd = BufReader::with_capacity(32 * 1024, File::open(rp)?);
                                if let Some((k, rid)) = read_snm_entry(&mut rd)? {
                                    heap.push(Reverse((k, rid, idx)));
                                }
                                readers.push(rd);
                            }

                            let mut cur_key: Option<String> = None;
                            let mut cur_group: Vec<u32> = Vec::new();
                            let mut cur_group_len = 0usize;
                            let mut win_buf: VecDeque<u32> = VecDeque::with_capacity((*window).saturating_add(1));
                            let mut kept_pos = 0u32;

                            let mut flush_group =
                                |group: &mut Vec<u32>, group_len: &mut usize, rm: &mut MmapMut| -> io::Result<()> {
                                    if *group_len == 0 {
                                        return Ok(());
                                    }
                                    if *group_len > *max_block_size {
                                        pass_stats.blocks_skipped_skew += 1;
                                        pass_stats.records_dropped_skew += *group_len as u64;
                                    } else if *window > 0 {
                                        for &rid in group.iter() {
                                            let off = (rid as usize) * 4;
                                            rm[off..off + 4].copy_from_slice(&kept_pos.to_le_bytes());
                                            kept_pos += 1;
                                            let b = RecordId(rid);
                                            for &prev in &win_buf {
                                                let a = RecordId(prev);
                                                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                                                pass_stats.pairs_raw += 1;
                                                if ext_link_allowed(store, model.link_mode, lo, hi)
                                                    && !ext_already_emitted(&prior_passes, store, lo, hi)
                                                {
                                                    pass_stats.pairs_emitted += 1;
                                                    if let Some(sp) = score_pair_ext_thresholded(
                                                        &scorer, model, store, &tf_dict, lo, hi,
                                                    ) {
                                                        pair_sink
                                                            .lock()
                                                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                                                            .write_one(sp)?;
                                                    }
                                                }
                                            }
                                            if win_buf.len() >= *window {
                                                win_buf.pop_front();
                                            }
                                            win_buf.push_back(rid);
                                        }
                                    }
                                    group.clear();
                                    *group_len = 0;
                                    Ok(())
                                };

                            while let Some(Reverse((k, rid, r_idx))) = heap.pop() {
                                if let Some((nk, nrid)) = read_snm_entry(&mut readers[r_idx])? {
                                    heap.push(Reverse((nk, nrid, r_idx)));
                                }
                                if cur_key.as_deref() != Some(k.as_str()) {
                                    flush_group(&mut cur_group, &mut cur_group_len, &mut rank_mmap)?;
                                    cur_key = Some(k);
                                }
                                cur_group_len += 1;
                                if cur_group_len <= *max_block_size {
                                    cur_group.push(rid);
                                } else if !cur_group.is_empty() {
                                    cur_group.clear();
                                }
                            }
                            flush_group(&mut cur_group, &mut cur_group_len, &mut rank_mmap)?;
                            if kept_pos >= 2 {
                                pass_stats.blocks_total = 1;
                            }
                            drop(readers);
                            for rp in &run_paths {
                                let _ = fs::remove_file(rp);
                            }
                        }
                    }

                    rank_mmap.flush()?;
                    let ro_mmap = rank_mmap.make_read_only()?;
                    let rank_region = Region::<u32>::from_mmap(Arc::new(ro_mmap), 0, n)
                        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "failed to map SNM rank"))?;
                    rank_region.advise_random();

                    blocking_stats.total_pairs_emitted += pass_stats.pairs_emitted;
                    blocking_stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
                    record_ext_skew_warning(&mut blocking_stats, &pass_stats, n);
                    blocking_stats.passes.push(pass_stats);
                    prior_passes.push(ExternalPriorPass::Snm { rank: rank_region, window: *window, _dir: snm_dir });
                }
                BlockingRule::MinHashLsh {
                    name,
                    column,
                    normalizer,
                    num_hashes,
                    bands,
                    shingle_k,
                    max_block_size,
                    stop_tokens,
                } => {
                    let src = resolve_ext_field(store, column, *normalizer);
                    let mut pass_stats = PassBlockStats {
                        pass_name: name.clone(),
                        spilled_to_disk: true,
                        spill_partitions: partitions,
                        ..PassBlockStats::default()
                    };
                    let mut skewed_keys_per_band: Vec<FastSet<u64>> = vec![FastSet::default(); *bands];
                    let lsh_dir = TempWorkDir::create("extlsh", spill_dir)?;
                    let mut lsh_hashes_region = Region::<u64>::empty();

                    if !matches!(src, ExtFieldSource::Missing) && *bands > 0 {
                        // Compute each record's `bands` MinHash hashes ONCE (parallelized in chunks) and
                        // stream straight to disk (`Mmap` + `MADV_RANDOM`), eliminating bands-times spill
                        // recomputation, O(B^2) inner-loop recomputation, and O(P) prior-pass recomputation!
                        let hashes_path = lsh_dir.path.join("lsh_hashes.bin");
                        {
                            let mut hw = BufWriter::with_capacity(256 * 1024, File::create(&hashes_path)?);
                            let chunk_rows = (8_192 * max_concurrent).max(8_192);
                            let mut base_r = 0usize;
                            while base_r < n {
                                let end_r = (base_r + chunk_rows).min(n);
                                let span = end_r - base_r;
                                let per_t = span.div_ceil(max_concurrent).max(1);
                                let chunks: Vec<Vec<u64>> = std::thread::scope(|s| {
                                    let mut hs = Vec::with_capacity(max_concurrent);
                                    for t in 0..max_concurrent {
                                        let lo_r = base_r + t * per_t;
                                        if lo_r >= end_r {
                                            break;
                                        }
                                        let hi_r = (lo_r + per_t).min(end_r);
                                        hs.push(s.spawn(move || {
                                            let mut buf = vec![0u64; (hi_r - lo_r) * *bands];
                                            for (idx, r) in (lo_r..hi_r).enumerate() {
                                                let bh = ext_lsh_hashes(
                                                    store,
                                                    src,
                                                    *num_hashes,
                                                    *bands,
                                                    *shingle_k,
                                                    stop_tokens,
                                                    RecordId(r as u32),
                                                );
                                                if bh.len() == *bands {
                                                    buf[idx * *bands..(idx + 1) * *bands].copy_from_slice(&bh);
                                                }
                                            }
                                            buf
                                        }));
                                    }
                                    let mut out = Vec::with_capacity(hs.len());
                                    for h in hs {
                                        let buf =
                                            h.join().map_err(|_| io::Error::other("ext lsh hash worker panicked"))?;
                                        out.push(buf);
                                    }
                                    Ok::<_, io::Error>(out)
                                })?;
                                for cbuf in chunks {
                                    hw.write_all(crate::region::as_bytes(&cbuf))?;
                                }
                                base_r = end_r;
                            }
                            hw.flush()?;
                        }
                        lsh_hashes_region = map_region_file::<u64>(&hashes_path, n * *bands)?;
                        lsh_hashes_region.advise_random();

                        let mut skew_dropped_bits = vec![0u64; n.div_ceil(64)];
                        for band in 0..*bands {
                            let mut spill = SpillPartitions::create(partitions, spill_dir)?;
                            for r in 0..n {
                                let h = lsh_hashes_region[r * *bands + band];
                                if h != 0 {
                                    spill.push(h, r as u32)?;
                                }
                            }
                            spill.flush_all()?;
                            let p_count = spill.partition_count();
                            let next_p = AtomicUsize::new(0);
                            let results: Vec<std::sync::Mutex<Option<io::Result<ExtPartOut>>>> =
                                (0..p_count).map(|_| std::sync::Mutex::new(None)).collect();
                            let spill_ref = &spill;
                            let prior_ref = &prior_passes;
                            let hashes_ref = &lsh_hashes_region;
                            let (prev_skewed_ref, cur_skewed_slice) = skewed_keys_per_band.split_at_mut(band);
                            let cur_skewed_band = &mut cur_skewed_slice[0];
                            let prev_skewed_ref: &[FastSet<u64>] = prev_skewed_ref;
                            let scorer_ref = &scorer;
                            let tf_ref = &tf_dict;
                            let sink_ref = &pair_sink;

                            let batch_size = (max_concurrent * 4).max(16);
                            let mut batch_start = 0usize;
                            while batch_start < p_count {
                                let batch_end = (batch_start + batch_size).min(p_count);
                                next_p.store(batch_start, Ordering::Relaxed);
                                std::thread::scope(|s| {
                                    for _ in 0..max_concurrent {
                                        let next_ref = &next_p;
                                        let res_ref = &results;
                                        s.spawn(move || {
                                            let mut local_pairs: Vec<ScoredPair> =
                                                Vec::with_capacity(WORKER_PAIR_FLUSH_BATCH);
                                            loop {
                                                let p = next_ref.fetch_add(1, Ordering::Relaxed);
                                                if p >= batch_end {
                                                    break;
                                                }
                                                let outcome: io::Result<ExtPartOut> = (|| {
                                                    let mut entries = spill_ref.read_partition(p)?;
                                                    entries.sort_unstable();
                                                    let mut out = ExtPartOut {
                                                        blocks_total: 0,
                                                        blocks_skipped_skew: 0,
                                                        records_dropped_skew: 0,
                                                        pairs_raw: 0,
                                                        pairs_emitted: 0,
                                                        skewed_keys: Vec::new(),
                                                    };
                                                    let mut i = 0usize;
                                                    while i < entries.len() {
                                                        let key = entries[i].0;
                                                        let mut j = i + 1;
                                                        while j < entries.len() && entries[j].0 == key {
                                                            j += 1;
                                                        }
                                                        let block_len = j - i;
                                                        if block_len >= 2 {
                                                            out.blocks_total += 1;
                                                            if block_len > *max_block_size {
                                                                out.blocks_skipped_skew += 1;
                                                                out.records_dropped_skew += block_len as u64;
                                                                out.skewed_keys.push(key);
                                                            } else {
                                                                for a_i in i..j {
                                                                    let a = RecordId(entries[a_i].1);
                                                                    let ba = a.as_usize() * *bands;
                                                                    for &(_, b_raw) in &entries[(a_i + 1)..j] {
                                                                        let b = RecordId(b_raw);
                                                                        if a == b {
                                                                            continue;
                                                                        }
                                                                        let (lo, hi) =
                                                                            if a < b { (a, b) } else { (b, a) };
                                                                        if band > 0 {
                                                                            let bb = b.as_usize() * *bands;
                                                                            let mut dup_prev = false;
                                                                            for pb in 0..band {
                                                                                let h = hashes_ref[ba + pb];
                                                                                if h != 0
                                                                                    && h == hashes_ref[bb + pb]
                                                                                    && !prev_skewed_ref[pb]
                                                                                        .contains(&h)
                                                                                {
                                                                                    dup_prev = true;
                                                                                    break;
                                                                                }
                                                                            }
                                                                            if dup_prev {
                                                                                continue;
                                                                            }
                                                                        }
                                                                        out.pairs_raw += 1;
                                                                        if ext_link_allowed(
                                                                            store,
                                                                            model.link_mode,
                                                                            lo,
                                                                            hi,
                                                                        ) && !ext_already_emitted(
                                                                            prior_ref, store, lo, hi,
                                                                        ) {
                                                                            out.pairs_emitted += 1;
                                                                            if let Some(sp) =
                                                                                score_pair_ext_thresholded(
                                                                                    scorer_ref, model, store, tf_ref,
                                                                                    lo, hi,
                                                                                )
                                                                            {
                                                                                local_pairs.push(sp);
                                                                                if local_pairs.len()
                                                                                    >= WORKER_PAIR_FLUSH_BATCH
                                                                                {
                                                                                    sink_ref
                                                                                        .lock()
                                                                                        .unwrap_or_else(
                                                                                            std::sync::PoisonError::into_inner,
                                                                                        )
                                                                                        .write_batch(&local_pairs)?;
                                                                                    local_pairs.clear();
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                        i = j;
                                                    }
                                                    if !local_pairs.is_empty() {
                                                        sink_ref
                                                            .lock()
                                                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                                                            .write_batch(&local_pairs)?;
                                                        local_pairs.clear();
                                                    }
                                                    Ok(out)
                                                })();
                                                *res_ref[p].lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                                                    Some(outcome);
                                            }
                                        });
                                    }
                                });

                                for slot in &results[batch_start..batch_end] {
                                    if let Some(res) =
                                        slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
                                    {
                                        let out = res?;
                                        pass_stats.blocks_total += out.blocks_total;
                                        pass_stats.blocks_skipped_skew += out.blocks_skipped_skew;
                                        pass_stats.pairs_raw += out.pairs_raw;
                                        pass_stats.pairs_emitted += out.pairs_emitted;
                                        for sk in out.skewed_keys {
                                            cur_skewed_band.insert(sk);
                                        }
                                    }
                                }
                                batch_start = batch_end;
                            }
                            if !cur_skewed_band.is_empty() {
                                for r in 0..n {
                                    let h = lsh_hashes_region[r * *bands + band];
                                    if h != 0 && cur_skewed_band.contains(&h) {
                                        skew_dropped_bits[r >> 6] |= 1u64 << (r & 63);
                                    }
                                }
                            }
                        }
                        pass_stats.records_dropped_skew =
                            skew_dropped_bits.iter().map(|w| u64::from(w.count_ones())).sum();
                    }

                    blocking_stats.total_pairs_emitted += pass_stats.pairs_emitted;
                    blocking_stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
                    record_ext_skew_warning(&mut blocking_stats, &pass_stats, n);
                    blocking_stats.passes.push(pass_stats);
                    prior_passes.push(ExternalPriorPass::Lsh {
                        bands: *bands,
                        hashes: lsh_hashes_region,
                        skewed_keys_per_band,
                        _dir: lsh_dir,
                    });
                }
            }
        }
    }

    drop(prior_passes);
    let mut sink = pair_sink.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    sink.writer.flush()?;
    drop(sink.writer);

    let scored_pairs = ExternalScoredPairs {
        path: pairs_path,
        count: sink.count,
        score_histogram: sink.score_histogram,
        veto_count: sink.veto_count,
        _work_dir: pair_dir,
    };

    // Step 3: Streaming file-backed Afforest WCC + local Anti-Chaining Correlation Clustering
    let ccfg = ClusterConfig {
        match_threshold: model.match_threshold,
        anti_chaining: model.anti_chaining,
        cut_threshold: model.anti_chaining_cut_threshold,
        missing_edge_penalty: model.anti_chaining_missing_edge_penalty,
    };
    let clusters =
        cluster_external(store, model, &scored_pairs, &ccfg, budget_bytes, spill_dir, opts.force_sharded_cluster)?;

    Ok(ExternalResolutionOutput { blocking_stats, scored_pairs, clusters, tf_dict })
}

#[inline]
fn mark_multi_bit(bits: &mut [u64], r: usize, count: &mut usize) {
    let mask = 1u64 << (r & 63);
    let word = &mut bits[r >> 6];
    if (*word & mask) == 0 {
        *word |= mask;
        *count += 1;
    }
}

#[inline]
fn is_multi_member(r: usize, bits: &[u64]) -> bool {
    (bits[r >> 6] & (1u64 << (r & 63))) != 0
}

#[inline]
#[expect(clippy::cast_possible_truncation, reason = "shard count mask (s_count - 1) is in 3..=127")]
fn root_shard(root: u32, s_count: usize) -> usize {
    (splitmix64(u64::from(root)) as usize) & (s_count - 1)
}

/// Detect transitive `cannot-link` conflicts inside `multi_comps` directly from the mmap'd store.
fn detect_ext_transitive_cannot_links(
    store: &ExternalRecordStore,
    model: &ModelSpec,
    cl_rules: &[usize],
    multi_comps: &[Vec<u32>],
    cannot_links: &mut FastSet<(u32, u32)>,
) -> Vec<ConflictKeyGroups> {
    let mut multi_key_groups: Vec<ConflictKeyGroups> = vec![Vec::new(); multi_comps.len()];
    if cl_rules.is_empty() || multi_comps.is_empty() {
        return multi_key_groups;
    }
    for (comp_idx, members) in multi_comps.iter().enumerate() {
        for &c_idx in cl_rules {
            let rule = &model.comparisons[c_idx];
            let validated_kind = rule.comparator.validated_id_kind();
            if rule.cannot_link_on_mismatch
                && rule.swap_column.is_none()
                && (validated_kind.is_some() || rule.comparator == ComparatorKind::Exact)
            {
                let mut populated: Vec<(u32, u64)> = Vec::new();
                let mut first_hash: Option<u64> = None;
                let mut has_conflict = false;
                for &rid in members {
                    let rec = RecordId(rid);
                    let v = store.norm(c_idx, rec);
                    if v.is_empty() {
                        continue;
                    }
                    let h = if let Some(kind) = validated_kind {
                        if store.is_valid_iin(c_idx, rec) == Some(true) {
                            if kind == crate::validators::ValidatedIdKind::KzIinBin
                                && v.len() == 12
                                && v.bytes().all(|x| x.is_ascii_digit())
                            {
                                fnv1a_64(v.as_bytes())
                            } else if let Some(canon) = crate::validators::normalize_and_validate_id(kind, v) {
                                fnv1a_64(canon.as_bytes())
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        }
                    } else {
                        fnv1a_64(v.as_bytes())
                    };
                    match first_hash {
                        None => first_hash = Some(h),
                        Some(f) if f != h => has_conflict = true,
                        _ => {}
                    }
                    populated.push((rid, h));
                }
                if has_conflict {
                    multi_key_groups[comp_idx].push(populated);
                }
            } else if rule.cannot_link_on_mismatch || rule.levels.iter().any(|l| l.cannot_link) {
                let mut by_val: FastMap<(&str, Option<&str>), Vec<u32>> = FastMap::default();
                for &rid in members {
                    let rec = RecordId(rid);
                    let v = store.norm(c_idx, rec);
                    if !v.is_empty() {
                        by_val.entry((v, store.swap(c_idx, rec))).or_default().push(rid);
                    }
                }
                let groups: Vec<_> = by_val.into_iter().collect();
                let g_lim = groups.len().min(4096);
                for (gi, ((va, sa), rids_a)) in groups.iter().take(g_lim).enumerate() {
                    let rep_a = RecordId(rids_a[0]);
                    for ((vb, sb), rids_b) in groups.iter().take(g_lim).skip(gi + 1) {
                        let rep_b = RecordId(rids_b[0]);
                        if evaluate_comparison_ext(
                            rule,
                            va,
                            vb,
                            store.is_valid_iin(c_idx, rep_a),
                            store.is_valid_iin(c_idx, rep_b),
                            *sa,
                            *sb,
                        )
                        .vetoed
                        {
                            for &ra in rids_a {
                                for &rb in rids_b {
                                    let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                                    cannot_links.insert((lo, hi));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    multi_key_groups
}

fn read_shard_nodes(path: &Path) -> io::Result<Vec<(u32, u32)>> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if !file_len.is_multiple_of(8) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("truncated node shard file {} ({file_len} bytes, expected multiple of 8)", path.display()),
        ));
    }
    let count = usize::try_from(file_len / 8).map_err(|_| {
        io::Error::new(ErrorKind::InvalidData, format!("node shard file {} exceeds addressable memory", path.display()))
    })?;
    let mut nodes = Vec::with_capacity(count);
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut buf = [0u8; 8];
    for _ in 0..count {
        reader.read_exact(&mut buf)?;
        let root = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let rec = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        nodes.push((root, rec));
    }
    Ok(nodes)
}

fn read_shard_cannot_links(path: &Path, cannot_links: &mut FastSet<(u32, u32)>) -> io::Result<()> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if !file_len.is_multiple_of(12) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("truncated cannot-link shard file {} ({file_len} bytes, expected multiple of 12)", path.display()),
        ));
    }
    let count = usize::try_from(file_len / 12).map_err(|_| {
        io::Error::new(
            ErrorKind::InvalidData,
            format!("cannot-link shard file {} exceeds addressable memory", path.display()),
        )
    })?;
    let mut reader = BufReader::with_capacity(32 * 1024, file);
    let mut buf = [0u8; 12];
    for _ in 0..count {
        reader.read_exact(&mut buf)?;
        let left = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let right = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        cannot_links.insert((left, right));
    }
    Ok(())
}

fn read_shard_edges(path: &Path, edge_weights: &mut FastMap<(u32, u32), f32>) -> io::Result<()> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if !file_len.is_multiple_of(16) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("truncated edge shard file {} ({file_len} bytes, expected multiple of 16)", path.display()),
        ));
    }
    let count = usize::try_from(file_len / 16).map_err(|_| {
        io::Error::new(ErrorKind::InvalidData, format!("edge shard file {} exceeds addressable memory", path.display()))
    })?;
    edge_weights.reserve(count);
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut buf = [0u8; 16];
    for _ in 0..count {
        reader.read_exact(&mut buf)?;
        let left = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let right = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let prob = f32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        edge_weights.entry((left, right)).and_modify(|w| *w = w.max(prob)).or_insert(prob);
    }
    Ok(())
}

fn read_refined_cluster(r: &mut BufReader<File>, members_buf: &mut Vec<u32>) -> io::Result<Option<(u32, f32)>> {
    let mut hdr = [0u8; 12];
    loop {
        match r.read(&mut hdr[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    r.read_exact(&mut hdr[1..])?;
    let min_rec = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if len == 0 {
        return Err(io::Error::new(ErrorKind::InvalidData, "corrupted refined shard: cluster length is 0"));
    }
    let conf = f32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    members_buf.clear();
    // Cap initial pre-allocation so a corrupted length header fails with EOF instead of OOM abort.
    members_buf.reserve(len.min(4096));
    let mut mbuf = [0u8; 4];
    for _ in 0..len {
        r.read_exact(&mut mbuf)?;
        members_buf.push(u32::from_le_bytes(mbuf));
    }
    Ok(Some((min_rec, conf)))
}

enum RefinedClusterStream {
    InMemory {
        clusters: Vec<Vec<u32>>,
        confidences: Vec<f32>,
        next_idx: usize,
    },
    Sharded {
        total_clusters: usize,
        readers: Vec<BufReader<File>>,
        cur: Vec<Option<(u32, f32, Vec<u32>)>>,
        heap: BinaryHeap<Reverse<(u32, usize)>>,
        refined_paths: Vec<PathBuf>,
        // MUST BE LAST so readers close before temp directory removal on Windows!
        shard_dir: Arc<TempWorkDir>,
    },
}

impl RefinedClusterStream {
    fn total_clusters(&self) -> usize {
        match self {
            Self::InMemory { clusters, .. } => clusters.len(),
            Self::Sharded { total_clusters, .. } => *total_clusters,
        }
    }

    fn peek_min_rec(&self) -> Option<u32> {
        match self {
            Self::InMemory { clusters, next_idx, .. } => clusters.get(*next_idx).map(|c| c[0]),
            Self::Sharded { heap, .. } => heap.peek().map(|&Reverse((mr, _))| mr),
        }
    }

    fn emit_next<F>(&mut self, mut emit: F) -> io::Result<()>
    where
        F: FnMut(&[u32], f32) -> io::Result<()>,
    {
        match self {
            Self::InMemory { clusters, confidences, next_idx } => {
                let idx = *next_idx;
                emit(&clusters[idx], confidences[idx])?;
                *next_idx += 1;
                Ok(())
            }
            Self::Sharded { readers, cur, heap, .. } => {
                if let Some(Reverse((_, shard_idx))) = heap.pop()
                    && let Some((_, conf, mut members)) = cur[shard_idx].take()
                {
                    emit(&members, conf)?;
                    members.clear();
                    if let Some((next_min, next_conf)) = read_refined_cluster(&mut readers[shard_idx], &mut members)? {
                        heap.push(Reverse((next_min, shard_idx)));
                        cur[shard_idx] = Some((next_min, next_conf, members));
                    }
                }
                Ok(())
            }
        }
    }

    fn cleanup(self) {
        if let Self::Sharded { mut readers, refined_paths, shard_dir, .. } = self {
            readers.clear();
            for p in refined_paths {
                let _ = fs::remove_file(p);
            }
            drop(shard_dir);
        }
    }
}

/// 4-pass disk-sharded anti-chaining partitioner: bounds peak heap memory regardless of duplicate rate.
#[expect(clippy::too_many_arguments, reason = "internal 4-pass sharded partitioner consumes WCC state and store")]
#[expect(
    clippy::too_many_lines,
    reason = "4-pass disk-sharded refinement coordinates Passes A, B, C, and D reader init"
)]
#[expect(clippy::cast_possible_truncation, reason = "node IDs, cluster lengths, and shard indices fit in u32/usize")]
fn run_sharded_refinement(
    store: &ExternalRecordStore,
    model: &ModelSpec,
    cl_rules: &[usize],
    scored_pairs: &ExternalScoredPairs,
    cfg: &ClusterConfig,
    budget_bytes: usize,
    spill_dir: Option<&Path>,
    uf_path: &Path,
    parent_mmap: Option<MmapMut>,
    parent_vec: Vec<u32>,
    multi_bits: &[u64],
    multi_member_count: usize,
    est_working_bytes: u64,
) -> io::Result<(RefinedClusterStream, usize, usize)> {
    let record_count = store.len();
    let shard_dir = TempWorkDir::create("extcshard", spill_dir)?;

    if multi_member_count == 0 {
        drop(parent_mmap);
        drop(parent_vec);
        let _ = fs::remove_file(uf_path);
        return Ok((
            RefinedClusterStream::Sharded {
                total_clusters: 0,
                readers: Vec::new(),
                cur: Vec::new(),
                heap: BinaryHeap::new(),
                refined_paths: Vec::new(),
                shard_dir,
            },
            0,
            0,
        ));
    }

    // Choose power-of-2 shard count S in 4..=64 (at most 128 FDs in Pass B even with both edges + cl files).
    let target_shard_bytes = ((budget_bytes / 4).max(16 * 1024 * 1024)) as u64;
    let raw_s = est_working_bytes.div_ceil(target_shard_bytes).clamp(4, 64);
    let s_count = (raw_s as usize).next_power_of_two().clamp(4, 64);

    let node_paths: Vec<PathBuf> = (0..s_count).map(|s| shard_dir.path.join(format!("nodes_s{s:03}.bin"))).collect();
    let edge_paths: Vec<PathBuf> = (0..s_count).map(|s| shard_dir.path.join(format!("edges_s{s:03}.bin"))).collect();
    let cl_paths: Vec<PathBuf> = (0..s_count).map(|s| shard_dir.path.join(format!("cl_s{s:03}.bin"))).collect();

    // Pass A: Stream `(root: u32, rec: u32)` (8B LE) for every multi-member into `nodes_s{shard}.bin`.
    {
        let mut node_writers: Vec<BufWriter<File>> = Vec::with_capacity(s_count);
        for p in &node_paths {
            node_writers.push(BufWriter::with_capacity(16 * 1024, File::create(p)?));
        }
        let mut buf = [0u8; 8];
        if let Some(ref mm) = parent_mmap {
            for rec_idx in 0..record_count {
                if !is_multi_member(rec_idx, multi_bits) {
                    continue;
                }
                let root = read_u32_mmap(mm, rec_idx);
                let shard = root_shard(root, s_count);
                buf[0..4].copy_from_slice(&root.to_le_bytes());
                buf[4..8].copy_from_slice(&(rec_idx as u32).to_le_bytes());
                node_writers[shard].write_all(&buf)?;
            }
        } else {
            for (rec_idx, &root) in parent_vec.iter().enumerate() {
                if !is_multi_member(rec_idx, multi_bits) {
                    continue;
                }
                let shard = root_shard(root, s_count);
                buf[0..4].copy_from_slice(&root.to_le_bytes());
                buf[4..8].copy_from_slice(&(rec_idx as u32).to_le_bytes());
                node_writers[shard].write_all(&buf)?;
            }
        }
        for w in &mut node_writers {
            w.flush()?;
        }
    }

    // Pass B: Stream `scored_pairs.bin` once; route intra-component edges `(r, a, b, prob)` (16B)
    // and cannot-links `(r, a, b)` (12B) to shard writers, then immediately drop `uf_parent`!
    {
        let mut edge_writers: Vec<Option<BufWriter<File>>> = (0..s_count).map(|_| None).collect();
        let mut cl_writers: Vec<Option<BufWriter<File>>> = (0..s_count).map(|_| None).collect();
        let mut ebuf = [0u8; 16];
        let mut cbuf = [0u8; 12];
        scored_pairs.for_each(|p| {
            let (left, right) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
            if left == right || (right as usize) >= record_count {
                return Ok(());
            }
            if !is_multi_member(left as usize, multi_bits) || !is_multi_member(right as usize, multi_bits) {
                return Ok(());
            }
            let ra = if let Some(ref mm) = parent_mmap {
                read_u32_mmap(mm, left as usize)
            } else {
                parent_vec[left as usize]
            };
            let rb = if let Some(ref mm) = parent_mmap {
                read_u32_mmap(mm, right as usize)
            } else {
                parent_vec[right as usize]
            };
            if ra == rb {
                let shard = root_shard(ra, s_count);
                if p.vetoed {
                    let writer = if let Some(ref mut existing) = cl_writers[shard] {
                        existing
                    } else {
                        let created = BufWriter::with_capacity(8 * 1024, File::create(&cl_paths[shard])?);
                        cl_writers[shard].insert(created)
                    };
                    cbuf[0..4].copy_from_slice(&ra.to_le_bytes());
                    cbuf[4..8].copy_from_slice(&left.to_le_bytes());
                    cbuf[8..12].copy_from_slice(&right.to_le_bytes());
                    writer.write_all(&cbuf)?;
                } else {
                    let writer = if let Some(ref mut existing) = edge_writers[shard] {
                        existing
                    } else {
                        let created = BufWriter::with_capacity(16 * 1024, File::create(&edge_paths[shard])?);
                        edge_writers[shard].insert(created)
                    };
                    ebuf[0..4].copy_from_slice(&ra.to_le_bytes());
                    ebuf[4..8].copy_from_slice(&left.to_le_bytes());
                    ebuf[8..12].copy_from_slice(&right.to_le_bytes());
                    ebuf[12..16].copy_from_slice(&p.probability.to_le_bytes());
                    writer.write_all(&ebuf)?;
                }
            }
            Ok(())
        })?;
        for w in edge_writers.iter_mut().flatten() {
            w.flush()?;
        }
        for w in cl_writers.iter_mut().flatten() {
            w.flush()?;
        }
    }
    drop(parent_mmap);
    drop(parent_vec);
    let _ = fs::remove_file(uf_path);

    let link_only_sources = if model.link_mode == LinkMode::LinkOnly {
        SourceLookup::RawU16(store.source_ids.as_slice())
    } else {
        SourceLookup::None
    };

    // Pass C: Refine one shard at a time, stream sorted refined clusters to `refined_s{s}.bin`,
    // and immediately delete `nodes_s{s}.bin`, `edges_s{s}.bin`, `cl_s{s}.bin`!
    let mut total_refined_clusters = 0usize;
    let mut anti_chaining_splits = 0usize;
    let mut cannot_link_conflicts_resolved = 0usize;
    let mut refined_paths: Vec<PathBuf> = Vec::with_capacity(s_count);

    for shard_idx in 0..s_count {
        let mut nodes = read_shard_nodes(&node_paths[shard_idx])?;
        let _ = fs::remove_file(&node_paths[shard_idx]);

        if nodes.is_empty() {
            let _ = fs::remove_file(&edge_paths[shard_idx]);
            let _ = fs::remove_file(&cl_paths[shard_idx]);
            continue;
        }

        nodes.sort_unstable();
        let mut multi_comps: Vec<Vec<u32>> = Vec::new();
        let mut idx = 0usize;
        while idx < nodes.len() {
            let root = nodes[idx].0;
            let mut end = idx + 1;
            while end < nodes.len() && nodes[end].0 == root {
                end += 1;
            }
            let mut comp = Vec::with_capacity(end - idx);
            for &(_, rec) in &nodes[idx..end] {
                comp.push(rec);
            }
            multi_comps.push(comp);
            idx = end;
        }
        drop(nodes);

        let mut cannot_links: FastSet<(u32, u32)> = FastSet::default();
        if cl_paths[shard_idx].exists() {
            read_shard_cannot_links(&cl_paths[shard_idx], &mut cannot_links)?;
            let _ = fs::remove_file(&cl_paths[shard_idx]);
        }

        let multi_key_groups =
            detect_ext_transitive_cannot_links(store, model, cl_rules, &multi_comps, &mut cannot_links);

        let mut edge_weights: FastMap<(u32, u32), f32> = FastMap::default();
        if edge_paths[shard_idx].exists() {
            read_shard_edges(&edge_paths[shard_idx], &mut edge_weights)?;
            let _ = fs::remove_file(&edge_paths[shard_idx]);
        }

        let (mut refined_clusters, shard_splits, shard_cl_resolved) = refine_multi_components_ext(
            multi_comps,
            &multi_key_groups,
            &edge_weights,
            &cannot_links,
            link_only_sources,
            cfg,
        );
        anti_chaining_splits += shard_splits;
        cannot_link_conflicts_resolved += shard_cl_resolved;
        drop(multi_key_groups);
        drop(cannot_links);

        for cluster in &mut refined_clusters {
            cluster.sort_unstable();
        }
        refined_clusters.sort_unstable_by_key(|c| c[0]);
        let refined_confidences =
            compute_refined_cluster_confidences(&refined_clusters, &edge_weights, cfg.match_threshold);
        drop(edge_weights);

        if !refined_clusters.is_empty() {
            let rpath = shard_dir.path.join(format!("refined_s{shard_idx:03}.bin"));
            let mut writer = BufWriter::with_capacity(64 * 1024, File::create(&rpath)?);
            for (members, &conf) in refined_clusters.iter().zip(&refined_confidences) {
                writer.write_all(&members[0].to_le_bytes())?;
                writer.write_all(&(members.len() as u32).to_le_bytes())?;
                writer.write_all(&conf.to_le_bytes())?;
                for &rec in members {
                    writer.write_all(&rec.to_le_bytes())?;
                }
            }
            writer.flush()?;
            total_refined_clusters += refined_clusters.len();
            refined_paths.push(rpath);
        }
    }

    // Pass D setup: Open buffered readers over `refined_s*.bin` and prime the k-way `BinaryHeap`.
    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(refined_paths.len());
    let mut cur: Vec<Option<(u32, f32, Vec<u32>)>> = Vec::with_capacity(refined_paths.len());
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(refined_paths.len());
    for (idx, rpath) in refined_paths.iter().enumerate() {
        let mut rd = BufReader::with_capacity(16 * 1024, File::open(rpath)?);
        let mut buf = Vec::new();
        if let Some((min_rec, conf)) = read_refined_cluster(&mut rd, &mut buf)? {
            heap.push(Reverse((min_rec, idx)));
            cur.push(Some((min_rec, conf, buf)));
        } else {
            cur.push(None);
        }
        readers.push(rd);
    }

    Ok((
        RefinedClusterStream::Sharded {
            total_clusters: total_refined_clusters,
            readers,
            cur,
            heap,
            refined_paths,
            shard_dir,
        },
        anti_chaining_splits,
        cannot_link_conflicts_resolved,
    ))
}

/// File-backed or in-memory Afforest WCC + anti-chaining clustering producing a `Region`-backed [`ExternalClusterResult`].
#[expect(
    clippy::too_many_lines,
    reason = "external clustering combines mmap Afforest WCC, adaptive sharded refinement, and CSR emission"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "external clustering node, cluster, and CSR offset indices are bounded by u32 RecordId capacity"
)]
fn cluster_external(
    store: &ExternalRecordStore,
    model: &ModelSpec,
    scored_pairs: &ExternalScoredPairs,
    cfg: &ClusterConfig,
    budget_bytes: usize,
    spill_dir: Option<&Path>,
    force_sharded_cluster: bool,
) -> io::Result<ExternalClusterResult> {
    let n = store.len();
    if n == 0 {
        return Ok(ExternalClusterResult {
            record_to_cluster: Region::empty(),
            cluster_off: Region::owned(vec![0u32]),
            cluster_members: Region::empty(),
            cluster_confidence: Region::empty(),
            summary: ClusterSummary::default(),
            _work_dir: None,
        });
    }

    let work_dir = TempWorkDir::create("extcluster", spill_dir)?;
    let uf_path = work_dir.path.join("uf_parent.bin");
    let use_mmap_uf = n.saturating_mul(4) > budget_bytes / 2;

    // 1. Streaming Afforest WCC (4*N bytes: file-backed MmapMut when > budget/2, else Vec<u32>)
    let mut parent_vec: Vec<u32>;
    let mut parent_mmap: Option<MmapMut> = None;
    if use_mmap_uf {
        let f = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&uf_path)?;
        f.set_len((n as u64).saturating_mul(4))?;
        // SAFETY: exclusive temp file of exact length `4 * n`.
        let mut mm = unsafe { MmapMut::map_mut(&f)? };
        #[cfg(unix)]
        {
            let _ = mm.advise(memmap2::Advice::Random);
        }
        for i in 0..n {
            mm[i * 4..(i + 1) * 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        parent_mmap = Some(mm);
        parent_vec = Vec::new();
    } else {
        parent_vec = (0..n as u32).collect();
    }

    // Pass 1 over scored_pairs.bin: union ONLY accepted positive match edges (zero RAM for unrelated vetoed pairs!)
    scored_pairs.for_each(|p| {
        if p.vetoed || f64::from(p.probability) < cfg.match_threshold {
            return Ok(());
        }
        let (a, b) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
        if a == b || (b as usize) >= n {
            return Ok(());
        }
        if let Some(ref mut mm) = parent_mmap {
            uf_union_mmap(mm, a as usize, b as usize);
        } else {
            uf_union_slice(&mut parent_vec, a as usize, b as usize);
        }
        Ok(())
    })?;

    // Full path compression
    if let Some(ref mut mm) = parent_mmap {
        for i in 0..n {
            let mut r = read_u32_mmap(mm, i) as usize;
            while read_u32_mmap(mm, r) as usize != r {
                r = read_u32_mmap(mm, r) as usize;
            }
            write_u32_mmap(mm, i, r as u32);
        }
    } else {
        for i in 0..n {
            let mut r = parent_vec[i] as usize;
            while parent_vec[r] as usize != r {
                r = parent_vec[r] as usize;
            }
            parent_vec[i] = r as u32;
        }
    }

    // Build 1-bit `multi_bits` (`N / 8` bytes) once so we know exact multi-record working memory before allocating.
    let mut multi_bits: Vec<u64> = vec![0u64; n.div_ceil(64)];
    let mut multi_member_count = 0usize;
    if let Some(ref mm) = parent_mmap {
        for i in 0..n {
            let r = read_u32_mmap(mm, i);
            if r != i as u32 {
                mark_multi_bit(&mut multi_bits, r as usize, &mut multi_member_count);
                mark_multi_bit(&mut multi_bits, i, &mut multi_member_count);
            }
        }
    } else {
        for (i, &r) in parent_vec.iter().enumerate() {
            if r != i as u32 {
                mark_multi_bit(&mut multi_bits, r as usize, &mut multi_member_count);
                mark_multi_bit(&mut multi_bits, i, &mut multi_member_count);
            }
        }
    }

    let cl_rules: Vec<usize> = model
        .comparisons
        .iter()
        .enumerate()
        .filter(|(_, r)| r.cannot_link_on_mismatch || r.levels.iter().any(|l| l.cannot_link))
        .map(|(idx, _)| idx)
        .collect();

    let est_working_bytes =
        (multi_member_count as u64).saturating_mul(40).saturating_add(scored_pairs.len().saturating_mul(24));
    let sharded_threshold = ((budget_bytes / 2).max(64 * 1024 * 1024)) as u64;
    let use_sharded = force_sharded_cluster || (multi_member_count > 0 && est_working_bytes > sharded_threshold);

    let (mut refined_stream, anti_chaining_splits, cannot_link_conflicts_resolved) = if use_sharded {
        run_sharded_refinement(
            store,
            model,
            &cl_rules,
            scored_pairs,
            cfg,
            budget_bytes,
            spill_dir,
            &uf_path,
            parent_mmap,
            parent_vec,
            &multi_bits,
            multi_member_count,
            est_working_bytes,
        )?
    } else {
        // Fast in-memory refinement path when estimated multi-record working memory fits comfortably in RAM.
        let mut cannot_links: FastSet<(u32, u32)> = FastSet::default();
        let mut non_singleton_roots: FastMap<u32, Vec<u32>> = FastMap::default();
        if let Some(ref mm) = parent_mmap {
            for i in 0..n {
                let r = read_u32_mmap(mm, i);
                if r != i as u32 {
                    non_singleton_roots.entry(r).or_insert_with(|| vec![r]).push(i as u32);
                }
            }
        } else {
            for (i, &r) in parent_vec.iter().enumerate() {
                if r != i as u32 {
                    non_singleton_roots.entry(r).or_insert_with(|| vec![r]).push(i as u32);
                }
            }
        }

        let multi_comps: Vec<Vec<u32>> = non_singleton_roots.into_values().collect();
        let multi_key_groups =
            detect_ext_transitive_cannot_links(store, model, &cl_rules, &multi_comps, &mut cannot_links);

        // Pass 2 over scored_pairs.bin: index edge weights AND intra-component cannot-links ONLY for multi-record WCCs
        let mut edge_weights: FastMap<(u32, u32), f32> = FastMap::default();
        if !multi_comps.is_empty() {
            scored_pairs.for_each(|p| {
                let (a, b) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
                if a == b || (b as usize) >= n {
                    return Ok(());
                }
                if !is_multi_member(a as usize, &multi_bits) || !is_multi_member(b as usize, &multi_bits) {
                    return Ok(());
                }
                let ra =
                    if let Some(ref mm) = parent_mmap { read_u32_mmap(mm, a as usize) } else { parent_vec[a as usize] };
                let rb =
                    if let Some(ref mm) = parent_mmap { read_u32_mmap(mm, b as usize) } else { parent_vec[b as usize] };
                if ra == rb {
                    if p.vetoed {
                        cannot_links.insert((a, b));
                    } else {
                        edge_weights.entry((a, b)).and_modify(|w| *w = w.max(p.probability)).or_insert(p.probability);
                    }
                }
                Ok(())
            })?;
        }
        drop(parent_mmap);
        drop(parent_vec);
        let _ = fs::remove_file(&uf_path);

        let link_only_sources = if model.link_mode == LinkMode::LinkOnly {
            SourceLookup::RawU16(store.source_ids.as_slice())
        } else {
            SourceLookup::None
        };

        let (mut refined_clusters, anti_chaining_splits, cannot_link_conflicts_resolved) = refine_multi_components_ext(
            multi_comps,
            &multi_key_groups,
            &edge_weights,
            &cannot_links,
            link_only_sources,
            cfg,
        );
        drop(multi_key_groups);
        drop(cannot_links);

        for c in &mut refined_clusters {
            c.sort_unstable();
        }
        refined_clusters.sort_unstable_by_key(|c| c[0]);
        let refined_confidences =
            compute_refined_cluster_confidences(&refined_clusters, &edge_weights, cfg.match_threshold);
        drop(edge_weights);

        (
            RefinedClusterStream::InMemory {
                clusters: refined_clusters,
                confidences: refined_confidences,
                next_idx: 0,
            },
            anti_chaining_splits,
            cannot_link_conflicts_resolved,
        )
    };

    // Write final flat CSR cluster arrays directly to disk files so even 1B records stay bounded in RAM!
    let singleton_base_count = n - multi_member_count;
    let c_count = singleton_base_count + refined_stream.total_clusters();

    let r2c_path = work_dir.path.join("record_to_cluster.bin");
    let off_path = work_dir.path.join("cluster_off.bin");
    let mem_path = work_dir.path.join("cluster_members.bin");
    let conf_path = work_dir.path.join("cluster_confidence.bin");

    let r2c_file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&r2c_path)?;
    r2c_file.set_len((n as u64).saturating_mul(4))?;
    // SAFETY: exclusive temp file of length `4 * n`.
    let mut r2c_mmap = unsafe { MmapMut::map_mut(&r2c_file)? };
    #[cfg(unix)]
    {
        let _ = r2c_mmap.advise(memmap2::Advice::Random);
    }
    let mut off_w = BufWriter::with_capacity(64 * 1024, File::create(&off_path)?);
    let mut mem_w = BufWriter::with_capacity(64 * 1024, File::create(&mem_path)?);
    let mut conf_w = BufWriter::with_capacity(64 * 1024, File::create(&conf_path)?);

    off_w.write_all(&0u32.to_le_bytes())?;
    let mut members_written = 0u32;
    let mut singletons = 0usize;
    let mut max_cluster_size = 0usize;
    let mut s_rec = 0usize;
    let mut cid = 0u32;

    loop {
        while s_rec < n && is_multi_member(s_rec, &multi_bits) {
            s_rec += 1;
        }
        let next_s = if s_rec < n { Some(s_rec as u32) } else { None };
        let next_m = refined_stream.peek_min_rec();
        match (next_s, next_m) {
            (None, None) => break,
            (Some(sr), None) => {
                max_cluster_size = max_cluster_size.max(1);
                singletons += 1;
                conf_w.write_all(&1.0f32.to_le_bytes())?;
                write_u32_mmap(&mut r2c_mmap, sr as usize, cid);
                mem_w.write_all(&sr.to_le_bytes())?;
                members_written += 1;
                off_w.write_all(&members_written.to_le_bytes())?;
                cid += 1;
                s_rec += 1;
            }
            (Some(sr), Some(mr)) if sr < mr => {
                max_cluster_size = max_cluster_size.max(1);
                singletons += 1;
                conf_w.write_all(&1.0f32.to_le_bytes())?;
                write_u32_mmap(&mut r2c_mmap, sr as usize, cid);
                mem_w.write_all(&sr.to_le_bytes())?;
                members_written += 1;
                off_w.write_all(&members_written.to_le_bytes())?;
                cid += 1;
                s_rec += 1;
            }
            (_, Some(_)) => {
                refined_stream.emit_next(|members, conf| {
                    max_cluster_size = max_cluster_size.max(members.len());
                    if members.len() == 1 {
                        singletons += 1;
                    }
                    conf_w.write_all(&conf.to_le_bytes())?;
                    for &r in members {
                        write_u32_mmap(&mut r2c_mmap, r as usize, cid);
                        mem_w.write_all(&r.to_le_bytes())?;
                        members_written += 1;
                    }
                    off_w.write_all(&members_written.to_le_bytes())?;
                    cid += 1;
                    Ok(())
                })?;
            }
        }
    }

    refined_stream.cleanup();
    r2c_mmap.flush()?;
    let r2c_ro = r2c_mmap.make_read_only()?;
    off_w.flush()?;
    mem_w.flush()?;
    conf_w.flush()?;
    drop(off_w);
    drop(mem_w);
    drop(conf_w);

    let record_to_cluster = Region::<u32>::from_mmap(Arc::new(r2c_ro), 0, n)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "failed to map record_to_cluster"))?;
    let cluster_off = map_region_file::<u32>(&off_path, c_count + 1)?;
    let cluster_members = map_region_file::<u32>(&mem_path, n)?;
    let cluster_confidence = map_region_file::<f32>(&conf_path, c_count)?;

    let summary = ClusterSummary {
        record_count: n,
        cluster_count: c_count,
        singleton_clusters: singletons,
        multi_record_clusters: c_count - singletons,
        max_cluster_size,
        anti_chaining_splits,
        cannot_link_conflicts_resolved,
    };

    Ok(ExternalClusterResult {
        record_to_cluster,
        cluster_off,
        cluster_members,
        cluster_confidence,
        summary,
        _work_dir: Some(work_dir),
    })
}

#[inline]
fn read_u32_mmap(mm: &MmapMut, idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([mm[off], mm[off + 1], mm[off + 2], mm[off + 3]])
}

#[inline]
fn write_u32_mmap(mm: &mut MmapMut, idx: usize, val: u32) {
    let off = idx * 4;
    mm[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
#[expect(clippy::cast_possible_truncation, reason = "union-find node indices fit in u32 RecordId")]
fn uf_union_mmap(mm: &mut MmapMut, mut u: usize, mut v: usize) {
    while read_u32_mmap(mm, u) as usize != u {
        let p = read_u32_mmap(mm, u) as usize;
        let gp = read_u32_mmap(mm, p);
        write_u32_mmap(mm, u, gp);
        u = gp as usize;
    }
    while read_u32_mmap(mm, v) as usize != v {
        let p = read_u32_mmap(mm, v) as usize;
        let gp = read_u32_mmap(mm, p);
        write_u32_mmap(mm, v, gp);
        v = gp as usize;
    }
    if u < v {
        write_u32_mmap(mm, v, u as u32);
    } else if v < u {
        write_u32_mmap(mm, u, v as u32);
    }
}

#[inline]
#[expect(clippy::cast_possible_truncation, reason = "union-find node indices fit in u32 RecordId")]
fn uf_union_slice(parent: &mut [u32], mut u: usize, mut v: usize) {
    while parent[u] as usize != u {
        let gp = parent[parent[u] as usize];
        parent[u] = gp;
        u = gp as usize;
    }
    while parent[v] as usize != v {
        let gp = parent[parent[v] as usize];
        parent[v] = gp;
        v = gp as usize;
    }
    if u < v {
        parent[v] = u as u32;
    } else if v < u {
        parent[u] = v as u32;
    }
}

/// Stream Golden Records one cluster at a time directly from [`ExternalRecordStore`] + [`ExternalClusterResult`]
/// without ever allocating a full `Vec<GoldenRecord>` in RAM.
///
/// # Errors
///
/// Propagates any I/O error returned by `emit`.
#[expect(
    clippy::implicit_hasher,
    reason = "public survivorship API takes standard HashMap<String, SurvivorshipStrategy>"
)]
#[expect(clippy::cast_possible_truncation, reason = "cluster count is bounded by u32 ClusterId capacity")]
pub fn stream_golden_records<F>(
    store: &ExternalRecordStore,
    clusters: &ExternalClusterResult,
    survivorship: &HashMap<String, SurvivorshipStrategy>,
    mut emit: F,
) -> io::Result<()>
where
    F: FnMut(&GoldenRecord) -> io::Result<()>,
{
    let col_names = store.column_names();
    for cid in 0..clusters.cluster_count() {
        let members = clusters.members_of(ClusterId(cid as u32));
        let member_ids: Vec<String> = members.iter().map(|&r| store.record_key(RecordId(r)).to_string()).collect();
        let mut fields = BTreeMap::new();
        let mut lineage = BTreeMap::new();

        for (ci, col_name) in col_names.iter().enumerate() {
            let strat = survivorship.get(col_name).cloned().unwrap_or(SurvivorshipStrategy::MostFrequent);
            if let Some((val, src_rec)) = pick_ext_surviving(store, members, ci, &strat) {
                fields.insert(col_name.clone(), val.to_string());
                lineage.insert(col_name.clone(), store.record_key(src_rec).to_string());
            }
        }

        let gr = GoldenRecord {
            cluster_id: cid as u32,
            member_count: members.len(),
            member_ids,
            confidence: clusters.cluster_confidence[cid],
            fields,
            lineage,
        };
        emit(&gr)?;
    }
    Ok(())
}

fn pick_ext_surviving<'a>(
    store: &'a ExternalRecordStore,
    members: &[u32],
    col_idx: usize,
    strategy: &SurvivorshipStrategy,
) -> Option<(&'a str, RecordId)> {
    let mut populated: Vec<(RecordId, &'a str)> = Vec::new();
    for &r in members {
        let rid = RecordId(r);
        let v = store.raw(rid, col_idx);
        if !v.is_empty() {
            populated.push((rid, v));
        }
    }
    if populated.is_empty() {
        return None;
    }
    match strategy {
        SurvivorshipStrategy::First => Some((populated[0].1, populated[0].0)),
        SurvivorshipStrategy::Longest => populated
            .into_iter()
            .max_by(|a, b| {
                a.1.chars()
                    .count()
                    .cmp(&b.1.chars().count())
                    .then_with(|| a.1.len().cmp(&b.1.len()))
                    .then_with(|| b.0.cmp(&a.0))
            })
            .map(|(r, v)| (v, r)),
        SurvivorshipStrategy::MostComplete => populated
            .into_iter()
            .max_by(|a, b| store.non_empty_count(a.0).cmp(&store.non_empty_count(b.0)).then_with(|| b.0.cmp(&a.0)))
            .map(|(r, v)| (v, r)),
        SurvivorshipStrategy::SourcePriority { sources } => {
            for pref in sources {
                if let Some(&(rid, v)) = populated.iter().find(|&&(r, _)| store.source_name(store.source_id(r)) == pref)
                {
                    return Some((v, rid));
                }
            }
            Some((populated[0].1, populated[0].0))
        }
        SurvivorshipStrategy::MostFrequent => {
            let mut freq: HashMap<&'a str, (usize, RecordId)> = HashMap::new();
            for &(rid, v) in &populated {
                freq.entry(v).and_modify(|e| e.0 += 1).or_insert((1, rid));
            }
            freq.into_iter()
                .max_by(|(va, (ca, ra)), (vb, (cb, rb))| {
                    ca.cmp(cb)
                        .then_with(|| va.chars().count().cmp(&vb.chars().count()))
                        .then_with(|| va.len().cmp(&vb.len()))
                        .then_with(|| rb.0.cmp(&ra.0))
                })
                .map(|(v, (_, r))| (v, r))
        }
    }
}

/// Write a full, CRC32C-verified `RMATCH01` index directly from [`ExternalRecordStore`] and
/// [`ExternalResolutionOutput`] using `StreamingRmatchWriter` — zero giant `Vec<u8>` buffer in RAM!
///
/// # Errors
///
/// Returns an I/O error if temporary spill files or streaming `RMATCH01` output writes fail, or
/// [`ErrorKind::InvalidData`] if metadata serialization fails.
pub fn write_rmatch01_streaming(
    out_path: &Path,
    dataset: &str,
    store: &ExternalRecordStore,
    model: &ModelSpec,
    out: &ExternalResolutionOutput,
    memory_budget_mb: usize,
    spill_dir: Option<&Path>,
) -> io::Result<u64> {
    write_rmatch01_streaming_with_entity_ids(out_path, dataset, store, model, out, memory_budget_mb, spill_dir, None)
}

/// Streaming `RMATCH01` writer with optional persistent monotonic entity IDs (`(cluster_entity_ids, next_entity_id)`).
///
/// # Errors
///
/// Returns an I/O error if temporary spill files or streaming `RMATCH01` output writes fail, or
/// [`ErrorKind::InvalidInput`]/[`ErrorKind::InvalidData`] if entity ID length or metadata is invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "streaming RMATCH01 writer accepts external resolution artifacts plus optional persistent IDs"
)]
#[expect(clippy::too_many_lines, reason = "streaming RMATCH01 writer emits all 29..30 binary sections in wire order")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "RMATCH01 record/cluster/column counts and radix partition indices fit in u32/usize"
)]
pub fn write_rmatch01_streaming_with_entity_ids(
    out_path: &Path,
    dataset: &str,
    store: &ExternalRecordStore,
    model: &ModelSpec,
    out: &ExternalResolutionOutput,
    memory_budget_mb: usize,
    spill_dir: Option<&Path>,
    persistent_ids: Option<(&[u64], u64)>,
) -> io::Result<u64> {
    let n = store.len();
    let c = out.clusters.cluster_count();
    if let Some((pids, _)) = persistent_ids
        && pids.len() != c
    {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("cluster_entity_ids length ({}) does not match cluster_count ({c})", pids.len()),
        ));
    }
    let budget_bytes = memory_budget_mb.max(16).saturating_mul(1024 * 1024);
    let idx_dir = TempWorkDir::create("extidx", spill_dir)?;

    // 1. Build BlockingIndex sections via top-bit radix partitioning (bounded RAM!)
    let b_keys_path = idx_dir.path.join("b_keys.bin");
    let b_fence_path = idx_dir.path.join("b_fence.bin");
    let b_off_path = idx_dir.path.join("b_off.bin");
    let b_recs_path = idx_dir.path.join("b_recs.bin");
    let mut b_keys_w = BufWriter::with_capacity(64 * 1024, File::create(&b_keys_path)?);
    let mut b_fence_w = BufWriter::with_capacity(64 * 1024, File::create(&b_fence_path)?);
    let mut b_off_w = BufWriter::with_capacity(64 * 1024, File::create(&b_off_path)?);
    let mut b_recs_w = BufWriter::with_capacity(64 * 1024, File::create(&b_recs_path)?);
    b_off_w.write_all(&0u64.to_le_bytes())?;

    let mut block_pass_ranges = Vec::with_capacity(model.blocking.len() * 2);
    let mut block_fence_ranges = Vec::with_capacity(model.blocking.len() * 2);
    let mut b_keys_len = 0u64;
    let mut b_fence_len = 0u64;
    let mut b_recs_len = 0u64;

    let parts =
        ((n.saturating_mul(12)).div_ceil((budget_bytes / 4).max(65_536))).clamp(4, 128).next_power_of_two().min(128);
    let shift = 64 - parts.trailing_zeros();

    for rule in &model.blocking {
        let key_start = b_keys_len;
        let fence_start = b_fence_len;
        match rule {
            BlockingRule::Equi { fields, max_block_size, .. } => {
                let sources: Vec<ExtFieldSource> =
                    fields.iter().map(|f| resolve_ext_field(store, &f.column, f.normalizer)).collect();
                let pdir = TempWorkDir::create("bpost", spill_dir)?;
                let mut p_paths = Vec::with_capacity(parts);
                let mut p_w = Vec::with_capacity(parts);
                for p in 0..parts {
                    let pp = pdir.path.join(format!("p_{p:03}.bin"));
                    p_w.push(BufWriter::with_capacity(16 * 1024, File::create(&pp)?));
                    p_paths.push(pp);
                }
                for r in 0..n {
                    if let Some(h) = ext_equi_key(store, fields, &sources, r) {
                        let b = (h >> shift) as usize;
                        p_w[b].write_all(&h.to_le_bytes())?;
                        p_w[b].write_all(&(r as u32).to_le_bytes())?;
                    }
                }
                for w in &mut p_w {
                    w.flush()?;
                }
                drop(p_w);
                emit_radix_postings(
                    &p_paths,
                    *max_block_size,
                    key_start,
                    &mut b_keys_w,
                    &mut b_fence_w,
                    &mut b_off_w,
                    &mut b_recs_w,
                    &mut b_keys_len,
                    &mut b_fence_len,
                    &mut b_recs_len,
                )?;
            }
            BlockingRule::MinHashLsh {
                column,
                normalizer,
                num_hashes,
                bands,
                shingle_k,
                max_block_size,
                stop_tokens,
                ..
            } => {
                let src = resolve_ext_field(store, column, *normalizer);
                if !matches!(src, ExtFieldSource::Missing) && *bands > 0 {
                    let pdir = TempWorkDir::create("lpost", spill_dir)?;
                    let mut p_paths = Vec::with_capacity(parts);
                    let mut p_w = Vec::with_capacity(parts);
                    for p in 0..parts {
                        let pp = pdir.path.join(format!("p_{p:03}.bin"));
                        p_w.push(BufWriter::with_capacity(16 * 1024, File::create(&pp)?));
                        p_paths.push(pp);
                    }
                    for r in 0..n {
                        for h in
                            ext_lsh_hashes(store, src, *num_hashes, *bands, *shingle_k, stop_tokens, RecordId(r as u32))
                        {
                            if h != 0 {
                                let b = (h >> shift) as usize;
                                p_w[b].write_all(&h.to_le_bytes())?;
                                p_w[b].write_all(&(r as u32).to_le_bytes())?;
                            }
                        }
                    }
                    for w in &mut p_w {
                        w.flush()?;
                    }
                    drop(p_w);
                    emit_radix_postings(
                        &p_paths,
                        *max_block_size,
                        key_start,
                        &mut b_keys_w,
                        &mut b_fence_w,
                        &mut b_off_w,
                        &mut b_recs_w,
                        &mut b_keys_len,
                        &mut b_fence_len,
                        &mut b_recs_len,
                    )?;
                }
            }
            BlockingRule::SortedNeighborhood { .. } => {}
        }
        block_pass_ranges.push(key_start);
        block_pass_ranges.push(b_keys_len);
        block_fence_ranges.push(fence_start);
        block_fence_ranges.push(b_fence_len);
    }
    b_keys_w.flush()?;
    b_fence_w.flush()?;
    b_off_w.flush()?;
    b_recs_w.flush()?;
    drop(b_keys_w);
    drop(b_fence_w);
    drop(b_off_w);
    drop(b_recs_w);

    // 2. Build SNM sorted-key range index sections via external merge-sort
    let snm_blob_path = idx_dir.path.join("snm_blob.bin");
    let snm_off_path = idx_dir.path.join("snm_off.bin");
    let snm_recs_path = idx_dir.path.join("snm_recs.bin");
    let mut snm_blob_w = BufWriter::with_capacity(64 * 1024, File::create(&snm_blob_path)?);
    let mut snm_off_w = BufWriter::with_capacity(64 * 1024, File::create(&snm_off_path)?);
    let mut snm_recs_w = BufWriter::with_capacity(64 * 1024, File::create(&snm_recs_path)?);
    snm_off_w.write_all(&0u64.to_le_bytes())?;
    let mut snm_pass_ranges = Vec::with_capacity(model.blocking.len() * 2);
    let mut snm_blob_bytes = 0u64;
    let mut snm_recs_len = 0u64;

    for rule in &model.blocking {
        let start = snm_recs_len;
        if let BlockingRule::SortedNeighborhood { column, normalizer, max_block_size, stop_tokens, .. } = rule {
            let src = resolve_ext_field(store, column, *normalizer);
            if !matches!(src, ExtFieldSource::Missing) {
                let sdir = TempWorkDir::create("snmidx", spill_dir)?;
                let run_budget = (budget_bytes / 4).max(32 * 1024);
                let mut run_paths = Vec::new();
                let mut run_buf: Vec<(String, u32)> = Vec::new();
                let mut run_bytes = 0usize;
                for r in 0..n {
                    let rec = RecordId(r as u32);
                    let key_opt = match src {
                        ExtFieldSource::NormCol(ni) => {
                            let s = store.norm(ni, rec);
                            if s.is_empty() {
                                None
                            } else {
                                let f = strip_stop_tokens(s, stop_tokens);
                                if f.is_empty() { None } else { Some(f.into_owned()) }
                            }
                        }
                        ExtFieldSource::RawCol(ri, nm) => {
                            let s = normalize_value_cow(store.raw(rec, ri), nm);
                            if s.is_empty() {
                                None
                            } else {
                                let f = strip_stop_tokens(&s, stop_tokens);
                                if f.is_empty() { None } else { Some(f.into_owned()) }
                            }
                        }
                        ExtFieldSource::Missing => None,
                    };
                    if let Some(k) = key_opt {
                        run_bytes += k.len() + 32;
                        run_buf.push((k, r as u32));
                        if run_bytes >= run_budget {
                            flush_snm_idx_run(&sdir.path, &mut run_buf, &mut run_paths)?;
                            run_bytes = 0;
                        }
                    }
                }
                flush_snm_idx_run(&sdir.path, &mut run_buf, &mut run_paths)?;
                run_paths = reduce_snm_runs(&sdir.path, run_paths, 128)?;
                if !run_paths.is_empty() {
                    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(run_paths.len());
                    let mut heap: BinaryHeap<Reverse<(String, u32, usize)>> =
                        BinaryHeap::with_capacity(run_paths.len());
                    for (idx, rp) in run_paths.iter().enumerate() {
                        let mut rd = BufReader::with_capacity(32 * 1024, File::open(rp)?);
                        if let Some((k, rid)) = read_snm_entry(&mut rd)? {
                            heap.push(Reverse((k, rid, idx)));
                        }
                        readers.push(rd);
                    }
                    let mut cur_key: Option<String> = None;
                    let mut cur_group: Vec<u32> = Vec::new();
                    let mut cur_group_len = 0usize;
                    let mut flush_g = |ck: Option<&str>, grp: &mut Vec<u32>, grp_len: &mut usize| -> io::Result<()> {
                        if let Some(k) = ck
                            && *grp_len > 0
                            && *grp_len <= *max_block_size
                        {
                            for &rid in grp.iter() {
                                snm_blob_w.write_all(k.as_bytes())?;
                                snm_blob_bytes += k.len() as u64;
                                snm_off_w.write_all(&snm_blob_bytes.to_le_bytes())?;
                                snm_recs_w.write_all(&rid.to_le_bytes())?;
                                snm_recs_len += 1;
                            }
                        }
                        grp.clear();
                        *grp_len = 0;
                        Ok(())
                    };
                    while let Some(Reverse((k, rid, r_idx))) = heap.pop() {
                        if let Some((nk, nrid)) = read_snm_entry(&mut readers[r_idx])? {
                            heap.push(Reverse((nk, nrid, r_idx)));
                        }
                        if cur_key.as_deref() != Some(k.as_str()) {
                            flush_g(cur_key.as_deref(), &mut cur_group, &mut cur_group_len)?;
                            cur_key = Some(k);
                        }
                        cur_group_len += 1;
                        if cur_group_len <= *max_block_size {
                            cur_group.push(rid);
                        } else if !cur_group.is_empty() {
                            cur_group.clear();
                        }
                    }
                    flush_g(cur_key.as_deref(), &mut cur_group, &mut cur_group_len)?;
                }
            }
        }
        snm_pass_ranges.push(start);
        snm_pass_ranges.push(snm_recs_len);
    }
    snm_blob_w.flush()?;
    snm_off_w.flush()?;
    snm_recs_w.flush()?;
    drop(snm_blob_w);
    drop(snm_off_w);
    drop(snm_recs_w);

    // 3. Build RecordKey sorted hash index via top-bit radix partition (bounded RAM!)
    let kh_path = idx_dir.path.join("key_hashes.bin");
    let ki_path = idx_dir.path.join("key_ids.bin");
    {
        let pdir = TempWorkDir::create("kidx", spill_dir)?;
        let mut p_paths = Vec::with_capacity(parts);
        let mut p_w = Vec::with_capacity(parts);
        for p in 0..parts {
            let pp = pdir.path.join(format!("p_{p:03}.bin"));
            p_w.push(BufWriter::with_capacity(16 * 1024, File::create(&pp)?));
            p_paths.push(pp);
        }
        for r in 0..n {
            let h = fnv1a_64(store.record_key(RecordId(r as u32)).as_bytes());
            let b = (h >> shift) as usize;
            p_w[b].write_all(&h.to_le_bytes())?;
            p_w[b].write_all(&(r as u32).to_le_bytes())?;
        }
        for w in &mut p_w {
            w.flush()?;
        }
        drop(p_w);
        let mut key_hash_writer = BufWriter::with_capacity(64 * 1024, File::create(&kh_path)?);
        let mut key_id_writer = BufWriter::with_capacity(64 * 1024, File::create(&ki_path)?);
        for pp in &p_paths {
            let mut entries = read_u64_u32_file(pp)?;
            entries.sort_unstable();
            for (h, id) in entries {
                key_hash_writer.write_all(&h.to_le_bytes())?;
                key_id_writer.write_all(&id.to_le_bytes())?;
            }
        }
        key_hash_writer.flush()?;
        key_id_writer.flush()?;
    }

    // 4. Stream ALL 29 RMATCH01 sections directly to disk via StreamingRmatchWriter (ZERO giant Vec<u8>!)
    let model_payload = ModelSectionPayload {
        model: model.clone(),
        column_names: store.column_names().to_vec(),
        source_names: store.source_names().to_vec(),
    };
    let model_bytes = serde_json::to_vec(&model_payload).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
    let tf_legacy_bytes = encode_empty_legacy_tf_header(&out.tf_dict.col_meta, model.comparisons.len());
    let metadata = IndexMetadata {
        cluster_summary: out.clusters.summary.clone(),
        blocking_stats: out.blocking_stats.clone(),
        score_histogram: out.scored_pairs.score_histogram,
        veto_count: out.scored_pairs.veto_count,
        next_entity_id: persistent_ids.map(|(_, next_id)| next_id),
    };
    let meta_bytes = serde_json::to_vec(&metadata).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;

    let norm_total_bytes: u64 = store.norm_cols.iter().map(DiskStringColumn::byte_len).sum();
    let norm_slots = (model.comparisons.len() as u64).saturating_mul(n as u64);
    let cold_total_bytes: u64 = store.raw_cols.iter().map(DiskStringColumn::byte_len).sum();
    let cold_slots = (store.column_names().len() as u64).saturating_mul(n as u64);

    let has_pids = persistent_ids.is_some_and(|(pids, _)| !pids.is_empty());
    let sec_count = if has_pids { 30 } else { 29 };
    let mut writer = StreamingRmatchWriter::create(out_path, dataset, n as u32, c as u32, sec_count)?;
    writer.write_slice(SectionKind::ModelSection, &model_bytes)?;
    writer.write_slice(SectionKind::TfDictSection, &tf_legacy_bytes)?;
    writer.write_slice(SectionKind::BlockPassRanges, &block_pass_ranges)?;
    writer.write_reader(SectionKind::BlockPostingKeys, 8, b_keys_len, &mut File::open(&b_keys_path)?)?;
    writer.write_reader(SectionKind::BlockFenceIndex, 8, b_fence_len, &mut File::open(&b_fence_path)?)?;
    writer.write_slice(SectionKind::BlockFenceRanges, &block_fence_ranges)?;
    writer.write_reader(SectionKind::BlockPostingOff, 8, b_keys_len + 1, &mut File::open(&b_off_path)?)?;
    writer.write_reader(SectionKind::BlockPostingRecs, 4, b_recs_len, &mut File::open(&b_recs_path)?)?;

    writer.write_reader(
        SectionKind::RecordKeyBlob,
        1,
        store.record_keys.byte_len(),
        &mut File::open(store.record_keys.blob_path())?,
    )?;
    writer.write_reader(
        SectionKind::RecordKeyOff,
        8,
        (n + 1) as u64,
        &mut File::open(store.record_keys.off_path())?,
    )?;
    writer.write_reader(SectionKind::RecordKeyHashes, 8, n as u64, &mut File::open(&kh_path)?)?;
    writer.write_reader(SectionKind::RecordKeyIds, 4, n as u64, &mut File::open(&ki_path)?)?;
    writer.write_slice(SectionKind::RecordSourceIds, &store.source_ids)?;

    writer.write_streamed(SectionKind::NormColBlob, 1, norm_total_bytes, |sw| {
        let mut buf = vec![0u8; 256 * 1024];
        for col in &store.norm_cols {
            let mut f = File::open(col.blob_path())?;
            loop {
                let k = f.read(&mut buf)?;
                if k == 0 {
                    break;
                }
                sw.write_bytes(&buf[..k])?;
            }
        }
        Ok(())
    })?;
    writer.write_streamed(SectionKind::NormColOff, 8, norm_slots + 1, |sw| {
        let mut chunk = Vec::with_capacity(4096);
        chunk.push(0u64);
        let mut base = 0u64;
        for col in &store.norm_cols {
            for r in 0..n {
                chunk.push(base + col.off[r + 1]);
                if chunk.len() >= 4096 {
                    sw.write_pod(&chunk)?;
                    chunk.clear();
                }
            }
            base += col.byte_len();
        }
        if !chunk.is_empty() {
            sw.write_pod(&chunk)?;
        }
        Ok(())
    })?;

    writer.write_slice(SectionKind::RecordToCluster, &out.clusters.record_to_cluster)?;
    writer.write_slice(SectionKind::ClusterOff, &out.clusters.cluster_off)?;
    writer.write_slice(SectionKind::ClusterMembers, &out.clusters.cluster_members)?;
    writer.write_slice(SectionKind::ClusterConfidence, &out.clusters.cluster_confidence)?;

    writer.write_streamed(SectionKind::ColdAttrBlob, 1, cold_total_bytes, |sw| {
        let mut buf = vec![0u8; 256 * 1024];
        for col in &store.raw_cols {
            let mut f = File::open(col.blob_path())?;
            loop {
                let k = f.read(&mut buf)?;
                if k == 0 {
                    break;
                }
                sw.write_bytes(&buf[..k])?;
            }
        }
        Ok(())
    })?;
    writer.write_streamed(SectionKind::ColdAttrOff, 8, cold_slots + 1, |sw| {
        let mut chunk = Vec::with_capacity(4096);
        chunk.push(0u64);
        let mut base = 0u64;
        for col in &store.raw_cols {
            for r in 0..n {
                chunk.push(base + col.off[r + 1]);
                if chunk.len() >= 4096 {
                    sw.write_pod(&chunk)?;
                    chunk.clear();
                }
            }
            base += col.byte_len();
        }
        if !chunk.is_empty() {
            sw.write_pod(&chunk)?;
        }
        Ok(())
    })?;

    writer.write_slice(SectionKind::SnmPassRanges, &snm_pass_ranges)?;
    writer.write_reader(SectionKind::SnmKeyBlob, 1, snm_blob_bytes, &mut File::open(&snm_blob_path)?)?;
    writer.write_reader(SectionKind::SnmKeyOff, 8, snm_recs_len + 1, &mut File::open(&snm_off_path)?)?;
    writer.write_reader(SectionKind::SnmRecs, 4, snm_recs_len, &mut File::open(&snm_recs_path)?)?;
    writer.write_slice(SectionKind::MetadataJson, &meta_bytes)?;
    writer.write_slice(SectionKind::TfColMeta, &out.tf_dict.col_meta)?;
    writer.write_slice(SectionKind::TfHashes, &out.tf_dict.hashes)?;
    writer.write_slice(SectionKind::TfCounts, &out.tf_dict.counts)?;
    if let Some((pids, _)) = persistent_ids
        && !pids.is_empty()
    {
        writer.write_slice(SectionKind::ClusterPersistentIds, pids)?;
    }

    writer.finish()
}

#[expect(clippy::cast_possible_truncation, reason = "SNM blocking key byte lengths fit in u32")]
fn flush_snm_idx_run(dir: &Path, buf: &mut Vec<(String, u32)>, paths: &mut Vec<PathBuf>) -> io::Result<()> {
    if buf.is_empty() {
        return Ok(());
    }
    buf.sort_unstable();
    let rp = dir.join(format!("r_{:05}.bin", paths.len()));
    let mut w = BufWriter::with_capacity(64 * 1024, File::create(&rp)?);
    for (k, rid) in buf.iter() {
        let kb = k.as_bytes();
        w.write_all(&(kb.len() as u32).to_le_bytes())?;
        w.write_all(kb)?;
        w.write_all(&rid.to_le_bytes())?;
    }
    w.flush()?;
    paths.push(rp);
    buf.clear();
    Ok(())
}

fn read_u64_u32_file(path: &Path) -> io::Result<Vec<(u64, u32)>> {
    let f = File::open(path)?;
    let byte_len = usize::try_from(f.metadata()?.len()).unwrap_or(0);
    let mut out = Vec::with_capacity(byte_len / 12);
    let mut r = BufReader::with_capacity(64 * 1024, f);
    let mut buf = [0u8; 12];
    loop {
        match r.read_exact(&mut buf) {
            Ok(()) => {
                let h = u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]]);
                let id = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                out.push((h, id));
            }
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

#[expect(clippy::too_many_arguments, reason = "internal streaming helper updates multiple parallel section writers")]
fn emit_radix_postings(
    p_paths: &[PathBuf],
    max_block_size: usize,
    key_start: u64,
    b_keys_w: &mut BufWriter<File>,
    b_fence_w: &mut BufWriter<File>,
    b_off_w: &mut BufWriter<File>,
    b_recs_w: &mut BufWriter<File>,
    b_keys_len: &mut u64,
    b_fence_len: &mut u64,
    b_recs_len: &mut u64,
) -> io::Result<()> {
    for pp in p_paths {
        let mut entries = read_u64_u32_file(pp)?;
        entries.sort_unstable();
        entries.dedup();
        let mut i = 0usize;
        while i < entries.len() {
            let key = entries[i].0;
            let mut j = i + 1;
            while j < entries.len() && entries[j].0 == key {
                j += 1;
            }
            if j - i <= max_block_size {
                let local_key_idx = *b_keys_len - key_start;
                if local_key_idx.is_multiple_of(BLOCK_FENCE_STRIDE as u64) {
                    b_fence_w.write_all(&key.to_le_bytes())?;
                    *b_fence_len += 1;
                }
                b_keys_w.write_all(&key.to_le_bytes())?;
                *b_keys_len += 1;
                for &(_, rid) in &entries[i..j] {
                    b_recs_w.write_all(&rid.to_le_bytes())?;
                    *b_recs_len += 1;
                }
                b_off_w.write_all(&b_recs_len.to_le_bytes())?;
            }
            i = j;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{RmatchIndex, VerifyMode};
    use crate::pipeline::{RunOptions, evaluate_cluster_accuracy, generate_synthetic_kz_dataset, run_resolution};

    #[test]
    fn external_pipeline_matches_in_memory_and_streams_valid_rmatch01() {
        let (table, truth) = generate_synthetic_kz_dataset(500, 42);
        let model = ModelSpec::default_person_kz();

        // In-memory baseline
        let mem = run_resolution(&table, &model, &RunOptions::default()).expect("in-mem resolution");
        let mem_acc = evaluate_cluster_accuracy(&mem.clusters, &truth);

        // Stream identical rows into disk-backed ExternalRecordStore
        let mut builder = ExternalRecordStoreBuilder::create(table.column_names().to_vec(), &model, None).unwrap();
        let src_map: Vec<SourceId> = table.source_names().iter().map(|s| builder.intern_source(s)).collect();
        let mut vals = vec![""; table.column_names().len()];
        for r in 0..table.len() {
            let rid = RecordId(u32::try_from(r).unwrap());
            for (ci, slot) in vals.iter_mut().enumerate() {
                *slot = table.get(rid, ci);
            }
            let sid = src_map[table.source_id(rid).0 as usize];
            builder.push_row(table.record_key(rid), sid, &vals).unwrap();
        }
        let store = builder.finish().unwrap();

        let ext = run_external_resolution(
            &store,
            &model,
            &ExternalRunOptions {
                memory_budget_mb: 16,
                spill_dir: None,
                threads: Some(4),
                force_sharded_cluster: false,
            },
        )
        .expect("external resolution");

        assert_eq!(ext.blocking_stats.total_pairs_emitted, mem.blocking_stats.total_pairs_emitted);
        assert_eq!(ext.clusters.summary.cluster_count, mem.clusters.summary.cluster_count);
        assert_eq!(ext.clusters.summary.multi_record_clusters, mem.clusters.summary.multi_record_clusters);

        // Verify cluster accuracy is identical
        let mut truth_counts: FastMap<u32, u64> = FastMap::default();
        let mut pred_counts: FastMap<u32, u64> = FastMap::default();
        let mut pair_counts: FastMap<(u32, u32), u64> = FastMap::default();
        for i in 0..truth.len() {
            let t = truth[i];
            let p = ext.clusters.record_to_cluster[i];
            *truth_counts.entry(t).or_insert(0) += 1;
            *pred_counts.entry(p).or_insert(0) += 1;
            *pair_counts.entry((t, p)).or_insert(0) += 1;
        }
        let c2 = |k: u64| k.saturating_mul(k.saturating_sub(1)) / 2;
        let tp: u64 = pair_counts.values().copied().map(c2).sum();
        assert_eq!(tp, mem_acc.true_positives);

        // Verify streaming golden records
        let mut golden_cnt = 0usize;
        stream_golden_records(&store, &ext.clusters, &model.survivorship, |_| {
            golden_cnt += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(golden_cnt, ext.clusters.cluster_count());

        // Verify streaming RMATCH01 writer produces a CRC32C-verified zero-copy POD TF index!
        let out_dir = TempWorkDir::create("extidx_test", None).unwrap();
        let idx_path = out_dir.path.join("streamed.rmatch");
        let bytes_written =
            write_rmatch01_streaming(&idx_path, "ext_kz", &store, &model, &ext, 16, None).expect("stream RMATCH01");
        assert!(bytes_written > 0);

        let loaded = RmatchIndex::open(&idx_path, VerifyMode::Full).expect("open streamed RMATCH01");
        assert_eq!(loaded.record_count(), table.len());
        assert_eq!(loaded.cluster_count(), ext.clusters.cluster_count());
        assert!(
            loaded.tf_table.per_comparison.is_empty(),
            "new index must use zero-copy POD TF with zero heap FastMap"
        );
        assert!(loaded.tf_col(1).is_some(), "POD TF col 1 must be mapped zero-copy");

        // Test warm_hybrid & group_by_cluster
        loaded.warm_hybrid();
        let q = table.row_map(RecordId(0));
        let resp_all = loaded.match_record_grouped(&q, 10, 0.5, false);
        let resp_grouped = loaded.match_record_grouped(&q, 10, 0.5, true);
        assert!(!resp_all.hits.is_empty());
        assert!(!resp_grouped.hits.is_empty());
        let mut seen_cids = FastSet::default();
        for h in &resp_grouped.hits {
            assert!(seen_cids.insert(h.cluster_id), "group_by_cluster must emit each cluster at most once");
        }

        // Test open_shared zero-copy over Arc<[u8]>
        let raw_bytes: Arc<[u8]> = fs::read(&idx_path).unwrap().into();
        let shared_idx = RmatchIndex::open_shared(raw_bytes, VerifyMode::Full).expect("open_shared");
        assert_eq!(shared_idx.record_count(), loaded.record_count());
        assert_eq!(shared_idx.match_record(&q, 5, 0.5).hits.len(), loaded.match_record(&q, 5, 0.5).hits.len());
    }

    #[test]
    fn external_pipeline_edge_cases_and_all_blocking_kinds_match_in_memory() {
        let mut model = ModelSpec::default_person_kz();
        // Exercise Equi + SortedNeighborhood + MinHashLsh + stop_tokens together in external mode
        model.blocking.push(BlockingRule::SortedNeighborhood {
            name: "snm_name".into(),
            column: "name".into(),
            normalizer: NormalizeMode::KzRuLat,
            window: 4,
            max_block_size: 200,
            stop_tokens: vec!["mr".into()],
        });
        model.blocking.push(BlockingRule::MinHashLsh {
            name: "lsh_name".into(),
            column: "name".into(),
            normalizer: NormalizeMode::KzRuLat,
            num_hashes: 16,
            bands: 4,
            shingle_k: 3,
            max_block_size: 200,
            stop_tokens: vec!["mr".into()],
        });

        // 1. Empty (0 rows) and single-record (1 row) edge cases + streaming RMATCH01
        for count in [0usize, 1usize] {
            let mut b = ExternalRecordStoreBuilder::create(
                vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()],
                &model,
                None,
            )
            .unwrap();
            let s = b.intern_source("crm");
            if count == 1 {
                b.push_row("only_one", s, &["Nurlan Akhmetov", "", "1990-05-14", "+77015551234", "Astana"]).unwrap();
            }
            let st = b.finish().unwrap();
            let out = run_external_resolution(&st, &model, &ExternalRunOptions::default()).unwrap();
            assert_eq!(out.clusters.cluster_count(), count);
            let tmp = TempWorkDir::create("ext_edge_idx", None).unwrap();
            let p = tmp.path.join(format!("edge_{count}.rmatch"));
            write_rmatch01_streaming(&p, "edge", &st, &model, &out, 16, None).unwrap();
            let opened = RmatchIndex::open(&p, VerifyMode::Full).unwrap();
            assert_eq!(opened.record_count(), count);
            assert_eq!(opened.cluster_count(), count);
        }

        // 2. Multi-pass Equi + SNM + LSH canonical dedup parity with in-memory run_resolution
        let (table, _) = generate_synthetic_kz_dataset(120, 7);
        let mem = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        let mut b = ExternalRecordStoreBuilder::create(table.column_names().to_vec(), &model, None).unwrap();
        let src_map: Vec<SourceId> = table.source_names().iter().map(|s| b.intern_source(s)).collect();
        let mut vals = vec![""; table.column_names().len()];
        for r in 0..table.len() {
            let rid = RecordId(u32::try_from(r).unwrap());
            for (ci, slot) in vals.iter_mut().enumerate() {
                *slot = table.get(rid, ci);
            }
            b.push_row(table.record_key(rid), src_map[table.source_id(rid).0 as usize], &vals).unwrap();
        }
        let store = b.finish().unwrap();
        let ext = run_external_resolution(
            &store,
            &model,
            &ExternalRunOptions {
                memory_budget_mb: 16,
                spill_dir: None,
                threads: Some(2),
                force_sharded_cluster: false,
            },
        )
        .unwrap();
        assert_eq!(ext.blocking_stats.total_pairs_emitted, mem.blocking_stats.total_pairs_emitted);
        assert_eq!(ext.clusters.summary.cluster_count, mem.clusters.summary.cluster_count);
        for bad_idx in [usize::MAX, usize::MAX / 3, (usize::MAX / 3) + 1] {
            assert!(ext.tf_dict.tf_col(bad_idx).is_none());
        }
    }

    #[test]
    fn disk_string_column_rejects_corrupted_utf8_and_bad_offsets_without_ub() {
        let dir = TempWorkDir::create("corrupt_col", None).unwrap();
        let blob_path = dir.path.join("bad.blob");
        let off_path = dir.path.join("bad.off");

        // Row 0: valid "ok" (0..2), Row 1: invalid UTF-8 [0xFF, 0xFE] (2..4),
        // Row 2: inverted offsets (4..1), Row 3: end past blob EOF (1..999),
        // Row 4: huge u64::MAX offset (999..u64::MAX)
        fs::write(&blob_path, [b'o', b'k', 0xFF, 0xFE]).unwrap();
        let mut offs = Vec::new();
        for o in [0u64, 2, 4, 1, 999, u64::MAX] {
            offs.extend_from_slice(&o.to_le_bytes());
        }
        fs::write(&off_path, &offs).unwrap();

        let col = DiskStringColumn::open(blob_path, off_path, 5, 4).unwrap();
        assert_eq!(col.get(0), "ok");
        assert_eq!(col.try_get(0).unwrap(), "ok");

        let utf8_err = col.try_get(1).unwrap_err();
        assert_eq!(utf8_err.kind(), ErrorKind::InvalidData);
        assert!(utf8_err.to_string().contains("invalid UTF-8"), "unexpected error: {utf8_err}");

        let inverted_err = col.try_get(2).unwrap_err();
        assert_eq!(inverted_err.kind(), ErrorKind::InvalidData);
        assert!(inverted_err.to_string().contains("out of bounds"), "unexpected error: {inverted_err}");

        let past_eof_err = col.try_get(3).unwrap_err();
        assert_eq!(past_eof_err.kind(), ErrorKind::InvalidData);
        assert!(past_eof_err.to_string().contains("out of bounds"), "unexpected error: {past_eof_err}");

        let max_off_err = col.try_get(4).unwrap_err();
        assert_eq!(max_off_err.kind(), ErrorKind::InvalidData);

        let oob_err = col.try_get(5).unwrap_err();
        assert_eq!(oob_err.kind(), ErrorKind::InvalidData);

        let overflow_err = col.try_get(usize::MAX).unwrap_err();
        assert_eq!(overflow_err.kind(), ErrorKind::InvalidData);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = col.get(1);
        }));
        assert!(panicked.is_err(), "DiskStringColumn::get must panic cleanly on invalid UTF-8");

        // Empty column (0 rows, 0 bytes) and all-empty-string column (2 rows, 0 bytes)
        let empty_blob = dir.path.join("empty.blob");
        let empty_off = dir.path.join("empty.off");
        fs::write(&empty_blob, []).unwrap();
        fs::write(&empty_off, 0u64.to_le_bytes()).unwrap();
        let empty_col = DiskStringColumn::open(empty_blob, empty_off, 0, 0).unwrap();
        assert!(empty_col.is_empty());
        assert_eq!(empty_col.try_get(0).unwrap_err().kind(), ErrorKind::InvalidData);

        let blank_blob = dir.path.join("blank.blob");
        let blank_off = dir.path.join("blank.off");
        fs::write(&blank_blob, []).unwrap();
        let mut blank_offs = Vec::new();
        for o in [0u64, 0, 0] {
            blank_offs.extend_from_slice(&o.to_le_bytes());
        }
        fs::write(&blank_off, &blank_offs).unwrap();
        let blank_col = DiskStringColumn::open(blank_blob, blank_off, 2, 0).unwrap();
        assert_eq!(blank_col.try_get(0).unwrap(), "");
        assert_eq!(blank_col.get(1), "");
        assert_eq!(blank_col.try_get(2).unwrap_err().kind(), ErrorKind::InvalidData);
    }

    fn assert_clusters_bit_exact(a: &ExternalClusterResult, b: &ExternalClusterResult) {
        assert_eq!(a.cluster_count(), b.cluster_count());
        assert_eq!(a.record_to_cluster.as_slice(), b.record_to_cluster.as_slice());
        assert_eq!(a.cluster_off.as_slice(), b.cluster_off.as_slice());
        assert_eq!(a.cluster_members.as_slice(), b.cluster_members.as_slice());
        let a_bits: Vec<u32> = a.cluster_confidence.as_slice().iter().map(|v| v.to_bits()).collect();
        let b_bits: Vec<u32> = b.cluster_confidence.as_slice().iter().map(|v| v.to_bits()).collect();
        assert_eq!(a_bits, b_bits, "cluster_confidence must be bit-for-bit identical");
        assert_eq!(a.summary.record_count, b.summary.record_count);
        assert_eq!(a.summary.cluster_count, b.summary.cluster_count);
        assert_eq!(a.summary.singleton_clusters, b.summary.singleton_clusters);
        assert_eq!(a.summary.multi_record_clusters, b.summary.multi_record_clusters);
        assert_eq!(a.summary.max_cluster_size, b.summary.max_cluster_size);
        assert_eq!(a.summary.anti_chaining_splits, b.summary.anti_chaining_splits);
        assert_eq!(a.summary.cannot_link_conflicts_resolved, b.summary.cannot_link_conflicts_resolved);
    }

    #[test]
    fn sharded_clustering_matches_unsharded_bit_for_bit_on_synthetic_and_edge_cases() {
        let model = ModelSpec::default_person_kz();
        let (table, _) = generate_synthetic_kz_dataset(400, 99);
        let mut builder = ExternalRecordStoreBuilder::create(table.column_names().to_vec(), &model, None).unwrap();
        let src_map: Vec<SourceId> = table.source_names().iter().map(|s| builder.intern_source(s)).collect();
        let mut vals = vec![""; table.column_names().len()];
        for r in 0..table.len() {
            let rid = RecordId(u32::try_from(r).unwrap());
            for (ci, slot) in vals.iter_mut().enumerate() {
                *slot = table.get(rid, ci);
            }
            builder.push_row(table.record_key(rid), src_map[table.source_id(rid).0 as usize], &vals).unwrap();
        }
        let store = builder.finish().unwrap();

        let spill_root = TempWorkDir::create("sharded_parity_spill", None).unwrap();
        let unsharded = run_external_resolution(
            &store,
            &model,
            &ExternalRunOptions {
                memory_budget_mb: 16,
                spill_dir: Some(spill_root.path.clone()),
                threads: Some(4),
                force_sharded_cluster: false,
            },
        )
        .unwrap();
        let sharded = run_external_resolution(
            &store,
            &model,
            &ExternalRunOptions {
                memory_budget_mb: 16,
                spill_dir: Some(spill_root.path.clone()),
                threads: Some(4),
                force_sharded_cluster: true,
            },
        )
        .unwrap();

        assert!(unsharded.clusters.summary.multi_record_clusters > 0);
        assert!(unsharded.clusters.summary.singleton_clusters > 0);
        assert_clusters_bit_exact(&unsharded.clusters, &sharded.clusters);

        // Verify shard temp directory was cleaned up (no leaked extcshard_* dirs in spill_root).
        let leaked_shards = fs::read_dir(&spill_root.path)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with("rmatch_extcshard_"))
            .count();
        assert_eq!(leaked_shards, 0, "sharded clustering must not leak temp shard directories");

        // Singleton-only and empty inputs with force_sharded_cluster = true vs false.
        for count in [0usize, 5usize] {
            let mut b = ExternalRecordStoreBuilder::create(
                vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()],
                &model,
                None,
            )
            .unwrap();
            let s = b.intern_source("crm");
            for i in 0..count {
                b.push_row(&format!("u{i}"), s, &[&format!("UniquePerson{i}"), "", "1990-01-01", "", "Astana"])
                    .unwrap();
            }
            let st = b.finish().unwrap();
            let a = run_external_resolution(
                &st,
                &model,
                &ExternalRunOptions { force_sharded_cluster: false, ..ExternalRunOptions::default() },
            )
            .unwrap();
            let c = run_external_resolution(
                &st,
                &model,
                &ExternalRunOptions { force_sharded_cluster: true, ..ExternalRunOptions::default() },
            )
            .unwrap();
            assert_clusters_bit_exact(&a.clusters, &c.clusters);
        }
    }

    #[test]
    fn sharded_clustering_matches_unsharded_bit_for_bit_with_bridges_and_cannot_links() {
        let model = ModelSpec::default_person_kz();
        let iin1 = format!("90051430012{}", crate::normalize::compute_iin_bin_check_digit("90051430012").unwrap());
        let iin2 = format!("90051430099{}", crate::normalize::compute_iin_bin_check_digit("90051430099").unwrap());

        let mut b = ExternalRecordStoreBuilder::create(
            vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()],
            &model,
            None,
        )
        .unwrap();
        let s = b.intern_source("crm");
        // 0: singleton before multi clusters
        b.push_row("s0", s, &["Singleton Zero", "", "", "", ""]).unwrap();
        // 1..=6: two dense 3-cliques {1,2,3} and {4,5,6} joined by a single weak bridge (3,4)
        for i in 1..=6 {
            b.push_row(&format!("b{i}"), s, &["Bridge Node", "", "", "", ""]).unwrap();
        }
        // 7: singleton between clusters
        b.push_row("s7", s, &["Singleton Seven", "", "", "", ""]).unwrap();
        // 8, 9, 10: transitive IIN cannot-link chain 8(iin1) -- 9(empty) -- 10(iin2)
        b.push_row("t8", s, &["Nurlan Akhmetov", &iin1, "1990-05-14", "", "Astana"]).unwrap();
        b.push_row("t9", s, &["Nurlan Akhmetov", "", "1990-05-14", "", "Astana"]).unwrap();
        b.push_row("t10", s, &["Nurlan Akhmetov", &iin2, "1990-05-14", "", "Astana"]).unwrap();
        // 11, 12, 13: triangle with direct cannot-link veto on (11, 13)
        b.push_row("v11", s, &["Direct Veto", "", "", "", ""]).unwrap();
        b.push_row("v12", s, &["Direct Veto", "", "", "", ""]).unwrap();
        b.push_row("v13", s, &["Direct Veto", "", "", "", ""]).unwrap();
        // 14, 15: clean 2-record cluster
        b.push_row("c14", s, &["Clean Pair", "", "", "", ""]).unwrap();
        b.push_row("c15", s, &["Clean Pair", "", "", "", ""]).unwrap();
        // 16: trailing singleton
        b.push_row("s16", s, &["Singleton Sixteen", "", "", "", ""]).unwrap();
        let store = b.finish().unwrap();

        let pair_dir = TempWorkDir::create("bridge_cl_pairs", None).unwrap();
        let pairs_path = pair_dir.path.join("scored_pairs.bin");
        let pairs = [
            // Clique A {1,2,3}
            ScoredPair { left: RecordId(1), right: RecordId(2), weight: 10.0, probability: 0.99, vetoed: false },
            ScoredPair { left: RecordId(1), right: RecordId(3), weight: 10.0, probability: 0.99, vetoed: false },
            ScoredPair { left: RecordId(2), right: RecordId(3), weight: 10.0, probability: 0.99, vetoed: false },
            // Weak bridge (3,4)
            ScoredPair { left: RecordId(3), right: RecordId(4), weight: 3.0, probability: 0.86, vetoed: false },
            // Clique B {4,5,6}
            ScoredPair { left: RecordId(4), right: RecordId(5), weight: 10.0, probability: 0.99, vetoed: false },
            ScoredPair { left: RecordId(4), right: RecordId(6), weight: 10.0, probability: 0.99, vetoed: false },
            ScoredPair { left: RecordId(5), right: RecordId(6), weight: 10.0, probability: 0.99, vetoed: false },
            // Transitive IIN conflict chain 8--9--10
            ScoredPair { left: RecordId(8), right: RecordId(9), weight: 8.0, probability: 0.97, vetoed: false },
            ScoredPair { left: RecordId(9), right: RecordId(10), weight: 7.0, probability: 0.95, vetoed: false },
            // Direct cannot-link veto on (11,13)
            ScoredPair { left: RecordId(11), right: RecordId(12), weight: 9.0, probability: 0.98, vetoed: false },
            ScoredPair { left: RecordId(12), right: RecordId(13), weight: 8.0, probability: 0.96, vetoed: false },
            ScoredPair { left: RecordId(11), right: RecordId(13), weight: -20.0, probability: 0.0, vetoed: true },
            // Clean pair {14, 15}
            ScoredPair { left: RecordId(14), right: RecordId(15), weight: 9.0, probability: 0.99, vetoed: false },
        ];
        {
            let mut w = BufWriter::new(File::create(&pairs_path).unwrap());
            for p in pairs {
                w.write_all(&encode_scored_pair(p)).unwrap();
            }
            w.flush().unwrap();
        }
        let scored_pairs = ExternalScoredPairs {
            path: pairs_path,
            count: pairs.len() as u64,
            score_histogram: [0; 10],
            veto_count: 1,
            _work_dir: pair_dir,
        };
        let cfg = ClusterConfig {
            match_threshold: model.match_threshold,
            anti_chaining: true,
            cut_threshold: model.anti_chaining_cut_threshold,
            missing_edge_penalty: model.anti_chaining_missing_edge_penalty,
        };

        let unsharded = cluster_external(&store, &model, &scored_pairs, &cfg, 16 * 1024 * 1024, None, false).unwrap();
        let sharded = cluster_external(&store, &model, &scored_pairs, &cfg, 16 * 1024 * 1024, None, true).unwrap();

        assert!(unsharded.summary.anti_chaining_splits >= 3, "expected bridge + transitive + direct CL splits");
        assert!(unsharded.summary.cannot_link_conflicts_resolved >= 2);
        // Verify anti-chaining split cliques {1,2,3} and {4,5,6}
        assert_eq!(sharded.record_to_cluster[1], sharded.record_to_cluster[2]);
        assert_eq!(sharded.record_to_cluster[1], sharded.record_to_cluster[3]);
        assert_eq!(sharded.record_to_cluster[4], sharded.record_to_cluster[5]);
        assert_eq!(sharded.record_to_cluster[4], sharded.record_to_cluster[6]);
        assert_ne!(sharded.record_to_cluster[1], sharded.record_to_cluster[4]);
        // Verify transitive & direct cannot-links are strictly respected
        assert_ne!(sharded.record_to_cluster[8], sharded.record_to_cluster[10]);
        assert_ne!(sharded.record_to_cluster[11], sharded.record_to_cluster[13]);
        // Verify bit-for-bit parity across every array and summary counter
        assert_clusters_bit_exact(&unsharded, &sharded);
    }

    #[test]
    fn sharded_clustering_matches_unsharded_bit_for_bit_on_large_sparse_wcc() {
        // Construct a >256-node WCC (280 nodes: two 140-node symmetric halves bridged by weak ties)
        // PLUS 20 sibling 4-node clusters so `FastMap` capacities differ widely between sharded and
        // unsharded refinement — exercising `refine_large_component_sparse` and
        // `compute_refined_cluster_confidences` canonical ordering!
        let model = ModelSpec::default_person_kz();
        let mut b = ExternalRecordStoreBuilder::create(
            vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()],
            &model,
            None,
        )
        .unwrap();
        let s = b.intern_source("crm");
        let total_nodes = 280u32 + 20 * 4;
        for i in 0..total_nodes {
            b.push_row(&format!("lg_{i}"), s, &["Large Comp", "", "", "", ""]).unwrap();
        }
        let store = b.finish().unwrap();

        let pair_dir = TempWorkDir::create("large_wcc_pairs", None).unwrap();
        let pairs_path = pair_dir.path.join("scored_pairs.bin");
        let mut pair_count = 0u64;
        {
            let mut w = BufWriter::new(File::create(&pairs_path).unwrap());
            let mut emit = |a: u32, c: u32, prob: f32| {
                let sp =
                    ScoredPair { left: RecordId(a), right: RecordId(c), weight: 8.0, probability: prob, vetoed: false };
                w.write_all(&encode_scored_pair(sp)).unwrap();
                pair_count += 1;
            };
            // Half A: 0..140 symmetric 12-regular ring with varied probabilities
            for i in 0..140u32 {
                for delta in 1..=6u32 {
                    let j = (i + delta) % 140;
                    if i < j {
                        let prob = if (i + j).is_multiple_of(3) { 0.93 } else { 0.97 };
                        emit(i, j, prob);
                    }
                }
            }
            // Half B: 140..280 symmetric structure
            for i in 0..140u32 {
                for delta in 1..=6u32 {
                    let j = (i + delta) % 140;
                    if i < j {
                        let prob = if (i + j).is_multiple_of(3) { 0.93 } else { 0.97 };
                        emit(140 + i, 140 + j, prob);
                    }
                }
            }
            // Symmetric weak bridges between Half A and Half B
            emit(139, 140, 0.86);
            emit(0, 279, 0.86);
            // 20 sibling 4-node cliques in other shards
            for g in 0..20u32 {
                let base = 280 + g * 4;
                for x in 0..4u32 {
                    for y in (x + 1)..4u32 {
                        #[expect(clippy::cast_precision_loss, reason = "small test index converts cleanly to f32")]
                        let prob = 0.88 + 0.02 * ((x + y) as f32);
                        emit(base + x, base + y, prob);
                    }
                }
            }
            w.flush().unwrap();
        }
        let scored_pairs = ExternalScoredPairs {
            path: pairs_path,
            count: pair_count,
            score_histogram: [0; 10],
            veto_count: 0,
            _work_dir: pair_dir,
        };
        let cfg = ClusterConfig {
            match_threshold: model.match_threshold,
            anti_chaining: true,
            cut_threshold: model.anti_chaining_cut_threshold,
            missing_edge_penalty: model.anti_chaining_missing_edge_penalty,
        };

        let unsharded = cluster_external(&store, &model, &scored_pairs, &cfg, 16 * 1024 * 1024, None, false).unwrap();
        let sharded = cluster_external(&store, &model, &scored_pairs, &cfg, 16 * 1024 * 1024, None, true).unwrap();
        assert!(unsharded.summary.anti_chaining_splits >= 1);
        assert_clusters_bit_exact(&unsharded, &sharded);
    }

    #[test]
    fn shard_readers_reject_truncated_files_and_corrupted_refined_headers() {
        let dir = TempWorkDir::create("corrupt_shards", None).unwrap();

        // 1. Truncated nodes shard (not multiple of 8 bytes)
        let bad_nodes = dir.path.join("nodes_bad.bin");
        fs::write(&bad_nodes, [1u8; 5]).unwrap();
        assert_eq!(read_shard_nodes(&bad_nodes).unwrap_err().kind(), ErrorKind::InvalidData);

        // 2. Truncated cannot-link shard (not multiple of 12 bytes)
        let bad_cl = dir.path.join("cl_bad.bin");
        fs::write(&bad_cl, [2u8; 10]).unwrap();
        let mut cl_set = FastSet::default();
        assert_eq!(read_shard_cannot_links(&bad_cl, &mut cl_set).unwrap_err().kind(), ErrorKind::InvalidData);

        // 3. Truncated edges shard (not multiple of 16 bytes)
        let bad_edges = dir.path.join("edges_bad.bin");
        fs::write(&bad_edges, [3u8; 15]).unwrap();
        let mut ew_map = FastMap::default();
        assert_eq!(read_shard_edges(&bad_edges, &mut ew_map).unwrap_err().kind(), ErrorKind::InvalidData);

        // 4. Refined cluster with len == 0 -> InvalidData
        let zero_len = dir.path.join("refined_zero.bin");
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&0u32.to_le_bytes()); // min_rec
        hdr.extend_from_slice(&0u32.to_le_bytes()); // len = 0 (invalid)
        hdr.extend_from_slice(&1.0f32.to_le_bytes()); // conf
        fs::write(&zero_len, &hdr).unwrap();
        let mut rd = BufReader::new(File::open(&zero_len).unwrap());
        let mut members_buf = Vec::new();
        assert_eq!(read_refined_cluster(&mut rd, &mut members_buf).unwrap_err().kind(), ErrorKind::InvalidData);

        // 5. Refined cluster with huge corrupted len == u32::MAX -> clean UnexpectedEof (no OOM abort!)
        let huge_len = dir.path.join("refined_huge.bin");
        let mut hdr2 = Vec::new();
        hdr2.extend_from_slice(&0u32.to_le_bytes()); // min_rec
        hdr2.extend_from_slice(&u32::MAX.to_le_bytes()); // huge len
        hdr2.extend_from_slice(&1.0f32.to_le_bytes()); // conf
        fs::write(&huge_len, &hdr2).unwrap();
        let mut rd2 = BufReader::new(File::open(&huge_len).unwrap());
        assert_eq!(read_refined_cluster(&mut rd2, &mut members_buf).unwrap_err().kind(), ErrorKind::UnexpectedEof);
    }
}
