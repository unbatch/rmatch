//! Bounded-RAM multi-pass blocking: Equi-blocking, Sorted Neighborhood (SNM), and `MinHash` LSH
//! with external-memory disk-spilling, skew guards (`max_block_size`), and O(1) canonical pass
//! deduplication.

use std::borrow::Cow;
#[cfg(not(target_family = "wasm"))]
use std::cmp::Reverse;
#[cfg(not(target_family = "wasm"))]
use std::collections::{BinaryHeap, VecDeque};
#[cfg(not(target_family = "wasm"))]
use std::fs::{self, File};
use std::io;
#[cfg(not(target_family = "wasm"))]
use std::io::{BufReader, BufWriter, Read, Write};
#[cfg(not(target_family = "wasm"))]
use std::path::PathBuf;
#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

use crate::hash::{FastMap, fnv1a_64, fnv1a_64_update};
use crate::model::{BlockingField, BlockingRule, LinkMode, ModelSpec};
use crate::normalize::normalize_value_cow;
use crate::scoring::{CompiledScorer, NormalizedColumns, ScoredPair, TfTable};
use crate::similarity::minhash_signature;
use crate::storage::{RecordId, RecordTable, StringColumn};

/// Runtime configuration for candidate generation.
#[derive(Debug, Clone)]
pub struct BlockingConfig {
    /// Soft RAM budget in bytes before switching hash-partitioned blocking passes to external disk spill.
    pub memory_budget_bytes: usize,
    /// Linkage mode (`Dedupe` vs `LinkOnly`).
    pub link_mode: LinkMode,
    /// Optional directory for temporary spill partition files (defaults to `std::env::temp_dir()`).
    #[cfg(not(target_family = "wasm"))]
    pub spill_dir: Option<PathBuf>,
    /// Force external disk spill even on small tables (used by tests to exercise the exact spill codepath).
    pub force_external_spill: bool,
}

impl Default for BlockingConfig {
    fn default() -> Self {
        Self {
            memory_budget_bytes: 512 * 1024 * 1024,
            link_mode: LinkMode::Dedupe,
            #[cfg(not(target_family = "wasm"))]
            spill_dir: None,
            force_external_spill: false,
        }
    }
}

impl BlockingConfig {
    #[must_use]
    pub fn with_memory_budget_mb(mut self, mb: usize) -> Self {
        self.memory_budget_bytes = mb.max(1).saturating_mul(1024 * 1024);
        self
    }
}

/// Telemetry for one blocking pass.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PassBlockStats {
    pub pass_name: String,
    pub blocks_total: u64,
    pub blocks_skipped_skew: u64,
    #[serde(default)]
    pub records_dropped_skew: u64,
    pub pairs_raw: u64,
    pub pairs_emitted: u64,
    pub spilled_to_disk: bool,
    pub spill_partitions: usize,
}

/// Aggregate telemetry across all blocking passes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BlockingStats {
    pub passes: Vec<PassBlockStats>,
    pub total_pairs_emitted: u64,
    pub total_blocks_skipped_skew: u64,
    /// Recall-risk warnings emitted when a blocking pass drops >5% of records to `max_block_size` skew.
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Strip configured high-frequency stop tokens from a normalized string before blocking key extraction.
#[must_use]
pub fn strip_stop_tokens<'a>(s: &'a str, stop_tokens: &[String]) -> Cow<'a, str> {
    if stop_tokens.is_empty() || s.is_empty() {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    for tok in s.split_whitespace() {
        if stop_tokens.iter().any(|st| st.eq_ignore_ascii_case(tok)) {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    Cow::Owned(out)
}

#[expect(clippy::cast_precision_loss, reason = "skew warning percentage intentionally uses f64")]
fn record_skew_warning(stats: &mut BlockingStats, pass: &PassBlockStats, n: usize) {
    if n >= 20 && pass.records_dropped_skew > 0 {
        let pct = (pass.records_dropped_skew as f64 * 100.0) / n as f64;
        if pct > 5.0 {
            stats.warnings.push(format!(
                "blocking pass '{}' dropped {} records ({pct:.1}% > 5%) across {} skewed blocks; consider adding stop_tokens, a narrower composite key, or raising max_block_size",
                pass.pass_name, pass.records_dropped_skew, pass.blocks_skipped_skew
            ));
        }
    }
}

/// Compute the composite blocking key for a single record (or external query map) under an `Equi` rule.
/// Returns `None` if any participating field normalizes to empty.
#[must_use]
pub fn equi_key_from_values(fields: &[BlockingField], values: &[&str]) -> Option<u64> {
    let mut state = crate::hash::FNV1A_64_OFFSET;
    for (idx, field) in fields.iter().enumerate() {
        let raw = values.get(idx).copied().unwrap_or("");
        let norm = normalize_value_cow(raw, field.normalizer);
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
    // Avoid reserved sentinel `0`
    Some(if state == 0 { 1 } else { state })
}

/// Compute band hashes for a single normalized text under a `MinHashLsh` rule.
#[must_use]
#[expect(clippy::cast_possible_truncation, reason = "MinHash band index is mixed into u64 seed via low 32 bits")]
pub fn minhash_band_hashes(text: &str, num_hashes: usize, bands: usize, shingle_k: usize) -> Vec<u64> {
    if text.is_empty() || num_hashes == 0 || bands == 0 {
        return Vec::new();
    }
    let rows = num_hashes / bands;
    if rows == 0 {
        return Vec::new();
    }
    let sig = minhash_signature(text, num_hashes, shingle_k);
    let mut out = Vec::with_capacity(bands);
    for b in 0..bands {
        let mut h = fnv1a_64(&(b as u32).to_le_bytes());
        for &v in &sig[b * rows..(b + 1) * rows] {
            h = fnv1a_64_update(h, &v.to_le_bytes());
        }
        out.push(if h == 0 { 1 } else { h });
    }
    out
}

/// Slice prefix/suffix in Unicode characters (UTF-8 safe).
#[must_use]
pub fn slice_key_part(s: &str, prefix_len: Option<usize>, suffix_len: Option<usize>) -> &str {
    if let Some(p) = prefix_len {
        if p == 0 {
            return "";
        }
        match s.char_indices().nth(p) {
            Some((byte_idx, _)) => return &s[..byte_idx],
            None => return s,
        }
    }
    if let Some(suf) = suffix_len {
        if suf == 0 {
            return "";
        }
        let count = s.chars().count();
        if count <= suf {
            return s;
        }
        let skip = count - suf;
        match s.char_indices().nth(skip) {
            Some((byte_idx, _)) => return &s[byte_idx..],
            None => return "",
        }
    }
    s
}

/// Compact per-pass membership signature enabling O(1) canonical pass deduplication with zero pair `HashSet`.
enum PassSignature {
    /// Non-zero hash per record iff the record belonged to a non-skewed block in this Equi pass.
    Equi(Vec<u64>),
    /// Sorted rank per record (`u32::MAX` if absent/skipped) + window width for SNM pass.
    Snm { rank: Vec<u32>, window: usize },
    /// Flattened `(record * bands + b)` non-zero band hashes (0 if skewed/missing) for `MinHash` LSH pass.
    Lsh { bands: usize, hashes: Vec<u64> },
}

impl PassSignature {
    #[inline]
    fn emitted_pair(&self, a: RecordId, b: RecordId) -> bool {
        let ia = a.as_usize();
        let ib = b.as_usize();
        match self {
            Self::Equi(keys) => {
                let ka = keys[ia];
                ka != 0 && ka == keys[ib]
            }
            Self::Snm { rank, window } => {
                let ra = rank[ia];
                let rb = rank[ib];
                ra != u32::MAX && rb != u32::MAX && (ra.abs_diff(rb) as usize) <= *window
            }
            Self::Lsh { bands, hashes } => {
                let bands = *bands;
                let sa = &hashes[ia * bands..(ia + 1) * bands];
                let sb = &hashes[ib * bands..(ib + 1) * bands];
                for k in 0..bands {
                    let ha = sa[k];
                    if ha != 0 && ha == sb[k] {
                        return true;
                    }
                }
                false
            }
        }
    }
}

/// Pre-resolved column source for a single blocking field: either an already-normalized column
/// (zero redundant normalization!) or a raw column index + normalizer fallback.
enum FieldSource<'a> {
    PreNorm(&'a StringColumn),
    Raw(usize, crate::normalize::NormalizeMode),
    Missing,
}

fn resolve_field_source<'a>(
    table: &RecordTable,
    norm_cols: Option<&'a NormalizedColumns>,
    column: &str,
    normalizer: crate::normalize::NormalizeMode,
) -> FieldSource<'a> {
    if let Some(nc) = norm_cols
        && let Some(sc) = nc.find_column(column, normalizer)
    {
        return FieldSource::PreNorm(sc);
    }
    match table.column_index(column) {
        Some(ci) => FieldSource::Raw(ci, normalizer),
        None => FieldSource::Missing,
    }
}

#[inline]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row index fits in u32 RecordId")]
fn equi_key_from_sources(
    fields: &[BlockingField],
    sources: &[FieldSource<'_>],
    table: &RecordTable,
    r: usize,
) -> Option<u64> {
    let mut state = crate::hash::FNV1A_64_OFFSET;
    let rec = RecordId(r as u32);
    for (field, src) in fields.iter().zip(sources.iter()) {
        match src {
            FieldSource::PreNorm(col) => {
                let norm = col.get(r);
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
            FieldSource::Raw(ci, norm_mode) => {
                let raw = table.get(rec, *ci);
                if raw.is_empty() {
                    return None;
                }
                let norm = normalize_value_cow(raw, *norm_mode);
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
            FieldSource::Missing => return None,
        }
    }
    Some(if state == 0 { 1 } else { state })
}

/// Generate deduplicated candidate pairs `(a, b)` with `a < b` across all blocking rules,
/// invoking `emit(a, b)` for each unique pair.
///
/// # Errors
///
/// Returns an I/O error if disk-spilled blocking or external merge-sort fails.
pub fn generate_candidate_pairs<F>(
    table: &RecordTable,
    rules: &[BlockingRule],
    cfg: &BlockingConfig,
    emit: F,
) -> io::Result<BlockingStats>
where
    F: FnMut(RecordId, RecordId),
{
    generate_candidate_pairs_with_norm(table, rules, cfg, None, emit)
}

/// Same as [`generate_candidate_pairs`], reusing pre-normalized columns when `(column, normalizer)` matches.
///
/// # Errors
///
/// Returns an I/O error if disk-spilled blocking or external merge-sort fails.
pub fn generate_candidate_pairs_with_norm<F>(
    table: &RecordTable,
    rules: &[BlockingRule],
    cfg: &BlockingConfig,
    norm_cols: Option<&NormalizedColumns>,
    mut emit: F,
) -> io::Result<BlockingStats>
where
    F: FnMut(RecordId, RecordId),
{
    let n = table.len();
    let mut stats = BlockingStats::default();
    if n < 2 || rules.is_empty() {
        return Ok(stats);
    }

    let mut prior_sigs: Vec<PassSignature> = Vec::with_capacity(rules.len());

    for rule in rules {
        let (pass_stats, sig) = match rule {
            BlockingRule::Equi { name, fields, max_block_size } => {
                run_equi_pass(table, name, fields, *max_block_size, cfg, norm_cols, &prior_sigs, &mut emit)?
            }
            BlockingRule::SortedNeighborhood { name, column, normalizer, window, max_block_size, stop_tokens } => {
                run_snm_pass(
                    table,
                    name,
                    column,
                    *normalizer,
                    *window,
                    *max_block_size,
                    stop_tokens,
                    cfg,
                    norm_cols,
                    &prior_sigs,
                    &mut emit,
                )?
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
            } => run_lsh_pass(
                table,
                name,
                column,
                *normalizer,
                *num_hashes,
                *bands,
                *shingle_k,
                *max_block_size,
                stop_tokens,
                cfg,
                norm_cols,
                &prior_sigs,
                &mut emit,
            )?,
        };
        stats.total_pairs_emitted += pass_stats.pairs_emitted;
        stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
        record_skew_warning(&mut stats, &pass_stats, n);
        stats.passes.push(pass_stats);
        prior_sigs.push(sig);
    }

    Ok(stats)
}

/// High-throughput multi-threaded blocking + Fellegi-Sunter pair scoring.
///
/// Uses 64-bucket radix hash-partitioning and work-stealing across CPU cores on native targets
/// when `n >= 8_192` and in-memory budget allows, or multi-threaded bounded-RAM spilled partition
/// scoring under tight `--memory-budget-mb` / `--force-spill`, and clean streaming fallback on `wasm32`.
///
/// # Errors
///
/// Returns an I/O error if disk-spilled blocking or external merge-sort fails.
pub fn score_candidate_pairs_parallel(
    table: &RecordTable,
    model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    tf_table: &TfTable,
    cfg: &BlockingConfig,
    review_f32: f32,
) -> io::Result<(BlockingStats, Vec<ScoredPair>)> {
    let n = table.len();
    if n < 2 || model.blocking.is_empty() {
        return Ok((BlockingStats::default(), Vec::new()));
    }

    #[cfg(not(target_family = "wasm"))]
    {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(16);
        let estimated_bytes = n.saturating_mul(16).saturating_mul(2);
        if threads > 1 && !should_spill(estimated_bytes, cfg) && n >= 8_192 {
            return Ok(score_candidate_pairs_parallel_impl(
                table, model, norm_cols, tf_table, cfg, review_f32, threads,
            ));
        }
        if threads > 1 && should_spill(estimated_bytes, cfg) {
            return score_candidate_pairs_spilled_parallel(table, model, norm_cols, tf_table, cfg, threads);
        }
    }

    let _ = review_f32;
    let scorer = CompiledScorer::compile(model);
    let mut scored_pairs: Vec<ScoredPair> = Vec::new();
    let stats = generate_candidate_pairs_with_norm(table, &model.blocking, cfg, Some(norm_cols), |a, b| {
        if let Some(sp) = scorer.score_pair_thresholded(model, norm_cols, tf_table, a, b) {
            scored_pairs.push(sp);
        }
    })?;
    Ok((stats, scored_pairs))
}

/// Extract blocking keys for indexing into `RMATCH01` (`(pass_idx, key_hash, RecordId)`).
///
/// For `Equi` rules, emits 1 key per non-empty record; for `MinHashLsh`, emits `bands` keys per record;
/// for `SortedNeighborhood`, emits 4-char prefix equi-keys as a fast online fallback.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "blocking pass count fits in u16 and RecordTable row indices fit in u32 RecordId"
)]
pub fn extract_index_blocking_postings(table: &RecordTable, rules: &[BlockingRule]) -> Vec<(u16, Vec<(u64, u32)>)> {
    let n = table.len();
    let mut result = Vec::with_capacity(rules.len());

    for (pass_idx, rule) in rules.iter().enumerate() {
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        match rule {
            BlockingRule::Equi { fields, max_block_size, .. } => {
                let col_indices: Vec<Option<usize>> = fields.iter().map(|f| table.column_index(&f.column)).collect();
                let mut vals: Vec<&str> = vec![""; fields.len()];
                for r in 0..n {
                    let rec = RecordId(r as u32);
                    for (i, ci) in col_indices.iter().enumerate() {
                        vals[i] = ci.map_or("", |idx| table.get(rec, idx));
                    }
                    if let Some(h) = equi_key_from_values(fields, &vals) {
                        pairs.push((h, r as u32));
                    }
                }
                filter_skewed_postings(&mut pairs, *max_block_size);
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
                if let Some(ci) = table.column_index(column) {
                    for r in 0..n {
                        let norm = normalize_value_cow(table.get(RecordId(r as u32), ci), *normalizer);
                        let filtered = strip_stop_tokens(&norm, stop_tokens);
                        for h in minhash_band_hashes(&filtered, *num_hashes, *bands, *shingle_k) {
                            pairs.push((h, r as u32));
                        }
                    }
                }
                filter_skewed_postings(&mut pairs, *max_block_size);
            }
            BlockingRule::SortedNeighborhood { .. } => {
                // SortedNeighborhood passes use dedicated `SnmPassRanges`/`SnmKeyBlob`/`SnmRecs`
                // sections in `RMATCH01` for true ±window online probes; leave hash postings empty.
            }
        }
        result.push((pass_idx as u16, pairs));
    }
    result
}

/// Extract online query probe hashes for one blocking rule given an input record map.
#[must_use]
#[expect(clippy::implicit_hasher, reason = "public query API accepts standard HashMap<String, String>")]
pub fn query_probe_hashes_for_rule(
    rule: &BlockingRule,
    record: &std::collections::HashMap<String, String>,
) -> Vec<u64> {
    match rule {
        BlockingRule::Equi { fields, .. } => {
            let vals: Vec<&str> = fields.iter().map(|f| record.get(&f.column).map_or("", String::as_str)).collect();
            equi_key_from_values(fields, &vals).into_iter().collect()
        }
        BlockingRule::MinHashLsh { column, normalizer, num_hashes, bands, shingle_k, stop_tokens, .. } => {
            let raw = record.get(column).map_or("", String::as_str);
            let norm = normalize_value_cow(raw, *normalizer);
            let filtered = strip_stop_tokens(&norm, stop_tokens);
            minhash_band_hashes(&filtered, *num_hashes, *bands, *shingle_k)
        }
        BlockingRule::SortedNeighborhood { column, normalizer, stop_tokens, .. } => {
            let raw = record.get(column).map_or("", String::as_str);
            let norm = normalize_value_cow(raw, *normalizer);
            let filtered = strip_stop_tokens(&norm, stop_tokens);
            let pref = slice_key_part(&filtered, Some(4), None);
            if pref.is_empty() {
                Vec::new()
            } else {
                let h = fnv1a_64(pref.as_bytes());
                vec![if h == 0 { 1 } else { h }]
            }
        }
    }
}

fn filter_skewed_postings(pairs: &mut Vec<(u64, u32)>, max_block_size: usize) {
    pairs.sort_unstable();
    pairs.dedup();
    let mut write = 0usize;
    let mut i = 0usize;
    while i < pairs.len() {
        let key = pairs[i].0;
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == key {
            j += 1;
        }
        if j - i <= max_block_size {
            for k in i..j {
                pairs[write] = pairs[k];
                write += 1;
            }
        }
        i = j;
    }
    pairs.truncate(write);
}

#[inline]
fn link_allowed(table: &RecordTable, link_mode: LinkMode, a: RecordId, b: RecordId) -> bool {
    match link_mode {
        LinkMode::Dedupe => true,
        LinkMode::LinkOnly => table.source_id(a) != table.source_id(b),
    }
}

#[inline]
fn already_emitted(prior_sigs: &[PassSignature], a: RecordId, b: RecordId) -> bool {
    prior_sigs.iter().any(|sig| sig.emitted_pair(a, b))
}

#[expect(clippy::too_many_arguments, reason = "internal pass helper passes precomputed blocking context")]
#[cfg_attr(
    target_family = "wasm",
    expect(clippy::unnecessary_wraps, reason = "disk-spilling I/O errors only occur on non-wasm targets")
)]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
fn run_equi_pass<F>(
    table: &RecordTable,
    name: &str,
    fields: &[BlockingField],
    max_block_size: usize,
    cfg: &BlockingConfig,
    norm_cols: Option<&NormalizedColumns>,
    prior_sigs: &[PassSignature],
    emit: &mut F,
) -> io::Result<(PassBlockStats, PassSignature)>
where
    F: FnMut(RecordId, RecordId),
{
    let n = table.len();
    let sources: Vec<FieldSource<'_>> =
        fields.iter().map(|f| resolve_field_source(table, norm_cols, &f.column, f.normalizer)).collect();
    let mut rec_keys = vec![0u64; n];

    let estimated_bytes = n.saturating_mul(16).saturating_mul(2);
    let use_spill = should_spill(estimated_bytes, cfg);

    let mut stats = PassBlockStats { pass_name: name.to_string(), ..PassBlockStats::default() };

    #[cfg(not(target_family = "wasm"))]
    if use_spill {
        let partitions = choose_partition_count(estimated_bytes, cfg.memory_budget_bytes);
        stats.spilled_to_disk = true;
        stats.spill_partitions = partitions;
        let mut spill = SpillPartitions::create(partitions, cfg.spill_dir.as_deref())?;
        for (r, slot) in rec_keys.iter_mut().enumerate() {
            if let Some(h) = equi_key_from_sources(fields, &sources, table, r) {
                *slot = h;
                spill.push(h, r as u32)?;
            }
        }
        spill.flush_all()?;
        for p in 0..partitions {
            let mut entries = spill.read_partition(p)?;
            entries.sort_unstable();
            emit_sorted_block_entries(
                table,
                &entries,
                max_block_size,
                cfg.link_mode,
                prior_sigs,
                &mut rec_keys,
                &mut stats,
                emit,
            );
        }
        return Ok((stats, PassSignature::Equi(rec_keys)));
    }

    let _ = use_spill;
    let mut entries: Vec<(u64, u32)> = Vec::with_capacity(n);
    for (r, slot) in rec_keys.iter_mut().enumerate() {
        if let Some(h) = equi_key_from_sources(fields, &sources, table, r) {
            *slot = h;
            entries.push((h, r as u32));
        }
    }
    entries.sort_unstable();
    emit_sorted_block_entries(
        table,
        &entries,
        max_block_size,
        cfg.link_mode,
        prior_sigs,
        &mut rec_keys,
        &mut stats,
        emit,
    );
    Ok((stats, PassSignature::Equi(rec_keys)))
}

#[expect(clippy::too_many_arguments, reason = "internal pair emitter passes blocking pass state without extra wrapper")]
fn emit_sorted_block_entries<F>(
    table: &RecordTable,
    entries: &[(u64, u32)],
    max_block_size: usize,
    link_mode: LinkMode,
    prior_sigs: &[PassSignature],
    rec_keys: &mut [u64],
    stats: &mut PassBlockStats,
    emit: &mut F,
) where
    F: FnMut(RecordId, RecordId),
{
    let mut i = 0usize;
    while i < entries.len() {
        let key = entries[i].0;
        let mut j = i + 1;
        while j < entries.len() && entries[j].0 == key {
            j += 1;
        }
        let block_len = j - i;
        if block_len >= 2 {
            stats.blocks_total += 1;
            if block_len > max_block_size {
                stats.blocks_skipped_skew += 1;
                stats.records_dropped_skew += block_len as u64;
                // Clear signature for skipped records so later passes do NOT falsely skip them!
                for &(_, rid) in &entries[i..j] {
                    rec_keys[rid as usize] = 0;
                }
            } else {
                for p in i..j {
                    let a = RecordId(entries[p].1);
                    for &(_, b_raw) in &entries[(p + 1)..j] {
                        let b = RecordId(b_raw);
                        if a == b {
                            continue;
                        }
                        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                        stats.pairs_raw += 1;
                        if link_allowed(table, link_mode, lo, hi) && !already_emitted(prior_sigs, lo, hi) {
                            stats.pairs_emitted += 1;
                            emit(lo, hi);
                        }
                    }
                }
            }
        }
        i = j;
    }
}

#[expect(clippy::too_many_arguments, reason = "internal pass helper passes precomputed blocking context")]
#[cfg_attr(
    target_family = "wasm",
    expect(clippy::unnecessary_wraps, reason = "disk-spilling I/O errors only occur on non-wasm targets")
)]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices and SNM ranks fit in u32")]
fn run_snm_pass<F>(
    table: &RecordTable,
    name: &str,
    column: &str,
    normalizer: crate::normalize::NormalizeMode,
    window: usize,
    max_block_size: usize,
    stop_tokens: &[String],
    cfg: &BlockingConfig,
    norm_cols: Option<&NormalizedColumns>,
    prior_sigs: &[PassSignature],
    emit: &mut F,
) -> io::Result<(PassBlockStats, PassSignature)>
where
    F: FnMut(RecordId, RecordId),
{
    let n = table.len();
    let mut stats = PassBlockStats { pass_name: name.to_string(), ..PassBlockStats::default() };
    let mut rank = vec![u32::MAX; n];

    let src = resolve_field_source(table, norm_cols, column, normalizer);
    if matches!(src, FieldSource::Missing) {
        return Ok((stats, PassSignature::Snm { rank, window }));
    }

    #[cfg(not(target_family = "wasm"))]
    if should_spill(n.saturating_mul(32), cfg) {
        return run_snm_pass_external(table, name, &src, window, max_block_size, stop_tokens, cfg, prior_sigs, emit);
    }

    // Zero-clone index sort when pre-normalized column is directly usable (no stop_tokens mutation)
    let mut kept: Vec<u32> = Vec::with_capacity(n);
    if let FieldSource::PreNorm(col) = src
        && stop_tokens.is_empty()
    {
        let mut rids: Vec<u32> = (0..n as u32).filter(|&r| !col.get(r as usize).is_empty()).collect();
        rids.sort_unstable_by(|&a, &b| col.get(a as usize).cmp(col.get(b as usize)).then_with(|| a.cmp(&b)));
        let mut i = 0usize;
        while i < rids.len() {
            let k_i = col.get(rids[i] as usize);
            let mut j = i + 1;
            while j < rids.len() && col.get(rids[j] as usize) == k_i {
                j += 1;
            }
            if j - i > max_block_size {
                stats.blocks_skipped_skew += 1;
                stats.records_dropped_skew += (j - i) as u64;
            } else {
                kept.extend_from_slice(&rids[i..j]);
            }
            i = j;
        }
    } else {
        let mut items: Vec<(String, u32)> = Vec::with_capacity(n);
        match src {
            FieldSource::PreNorm(col) => {
                for r in 0..n {
                    let norm = col.get(r);
                    if !norm.is_empty() {
                        let filtered = strip_stop_tokens(norm, stop_tokens);
                        if !filtered.is_empty() {
                            items.push((filtered.into_owned(), r as u32));
                        }
                    }
                }
            }
            FieldSource::Raw(ci, nm) => {
                for r in 0..n {
                    let norm = normalize_value_cow(table.get(RecordId(r as u32), ci), nm);
                    if !norm.is_empty() {
                        let filtered = strip_stop_tokens(&norm, stop_tokens);
                        if !filtered.is_empty() {
                            items.push((filtered.into_owned(), r as u32));
                        }
                    }
                }
            }
            FieldSource::Missing => {}
        }
        items.sort_unstable();

        let mut i = 0usize;
        while i < items.len() {
            let mut j = i + 1;
            while j < items.len() && items[j].0 == items[i].0 {
                j += 1;
            }
            if j - i > max_block_size {
                stats.blocks_skipped_skew += 1;
                stats.records_dropped_skew += (j - i) as u64;
            } else {
                for &(_, rid) in &items[i..j] {
                    kept.push(rid);
                }
            }
            i = j;
        }
    }

    if kept.len() >= 2 {
        stats.blocks_total = 1;
    }
    for (pos, &rid) in kept.iter().enumerate() {
        rank[rid as usize] = pos as u32;
    }
    for idx in 0..kept.len() {
        let a = RecordId(kept[idx]);
        let end = (idx + 1).saturating_add(window).min(kept.len());
        for &other in &kept[(idx + 1)..end] {
            let b = RecordId(other);
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            stats.pairs_raw += 1;
            if link_allowed(table, cfg.link_mode, lo, hi) && !already_emitted(prior_sigs, lo, hi) {
                stats.pairs_emitted += 1;
                emit(lo, hi);
            }
        }
    }

    Ok((stats, PassSignature::Snm { rank, window }))
}

/// RAII guard removing a temporary spill directory on drop.
#[cfg(not(target_family = "wasm"))]
struct TempCleanupDir(PathBuf);

#[cfg(not(target_family = "wasm"))]
impl Drop for TempCleanupDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(not(target_family = "wasm"))]
const MAX_SNM_MERGE_FANIN: usize = 128;

/// External k-way merge-sort for `SortedNeighborhood` (bounded RAM under `--memory-budget-mb`).
#[cfg(not(target_family = "wasm"))]
#[expect(clippy::too_many_lines, reason = "external k-way merge-sort keeps run generation and merge loop cohesive")]
#[expect(clippy::too_many_arguments, reason = "internal pass helper passes precomputed blocking context")]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices, SNM key lengths, and ranks fit in u32")]
fn run_snm_pass_external<F>(
    table: &RecordTable,
    name: &str,
    src: &FieldSource<'_>,
    window: usize,
    max_block_size: usize,
    stop_tokens: &[String],
    cfg: &BlockingConfig,
    prior_sigs: &[PassSignature],
    emit: &mut F,
) -> io::Result<(PassBlockStats, PassSignature)>
where
    F: FnMut(RecordId, RecordId),
{
    let n = table.len();
    let mut stats = PassBlockStats { pass_name: name.to_string(), spilled_to_disk: true, ..PassBlockStats::default() };
    let mut rank = vec![u32::MAX; n];

    let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = cfg.spill_dir.as_deref().map_or_else(std::env::temp_dir, std::path::Path::to_path_buf);
    let dir = root.join(format!("rmatch_snm_{}_{seq}", std::process::id()));
    fs::create_dir_all(&dir)?;

    let _cleanup = TempCleanupDir(dir.clone());

    let run_byte_budget = (cfg.memory_budget_bytes / 4).max(16 * 1024);
    let mut run_paths: Vec<PathBuf> = Vec::new();
    let mut run_buf: Vec<(String, u32)> = Vec::new();
    let mut run_bytes = 0usize;

    let flush_run = |buf: &mut Vec<(String, u32)>, paths: &mut Vec<PathBuf>| -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        buf.sort_unstable();
        let path = dir.join(format!("run_{:05}.bin", paths.len()));
        let mut w = BufWriter::with_capacity(64 * 1024, File::create(&path)?);
        for (k, rid) in buf.iter() {
            let kb = k.as_bytes();
            w.write_all(&(kb.len() as u32).to_le_bytes())?;
            w.write_all(kb)?;
            w.write_all(&rid.to_le_bytes())?;
        }
        w.flush()?;
        paths.push(path);
        buf.clear();
        Ok(())
    };

    for r in 0..n {
        let key_opt: Option<String> = match *src {
            FieldSource::PreNorm(col) => {
                let s = col.get(r);
                if s.is_empty() {
                    None
                } else {
                    let f = strip_stop_tokens(s, stop_tokens);
                    if f.is_empty() { None } else { Some(f.into_owned()) }
                }
            }
            FieldSource::Raw(ci, nm) => {
                let s = normalize_value_cow(table.get(RecordId(r as u32), ci), nm);
                if s.is_empty() {
                    None
                } else {
                    let f = strip_stop_tokens(&s, stop_tokens);
                    if f.is_empty() { None } else { Some(f.into_owned()) }
                }
            }
            FieldSource::Missing => None,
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
    stats.spill_partitions = run_paths.len();

    if run_paths.is_empty() {
        return Ok((stats, PassSignature::Snm { rank, window }));
    }

    // Multi-level merge if run count > MAX_SNM_MERGE_FANIN to keep open file descriptors strictly bounded
    run_paths = reduce_snm_runs(&dir, run_paths, MAX_SNM_MERGE_FANIN)?;

    // Streaming k-way merge with run-length skew guard + sliding window ring buffer
    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(run_paths.len());
    let mut heap: BinaryHeap<Reverse<(String, u32, usize)>> = BinaryHeap::with_capacity(run_paths.len());
    for (idx, p) in run_paths.iter().enumerate() {
        let mut r = BufReader::with_capacity(32 * 1024, File::open(p)?);
        if let Some((k, rid)) = read_snm_entry(&mut r)? {
            heap.push(Reverse((k, rid, idx)));
        }
        readers.push(r);
    }

    let mut cur_key: Option<String> = None;
    let mut cur_group: Vec<u32> = Vec::new();
    let mut cur_group_len = 0usize;
    let eff_win = window.min(10_000);
    let mut win_buf: VecDeque<u32> = VecDeque::with_capacity(eff_win.saturating_add(1));
    let mut kept_pos = 0u32;

    let mut flush_group = |group: &mut Vec<u32>, group_len: &mut usize| {
        if *group_len == 0 {
            return;
        }
        if *group_len > max_block_size {
            stats.blocks_skipped_skew += 1;
            stats.records_dropped_skew += *group_len as u64;
        } else if eff_win > 0 {
            for &rid in group.iter() {
                rank[rid as usize] = kept_pos;
                kept_pos += 1;
                let b = RecordId(rid);
                for &prev in &win_buf {
                    let a = RecordId(prev);
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    stats.pairs_raw += 1;
                    if link_allowed(table, cfg.link_mode, lo, hi) && !already_emitted(prior_sigs, lo, hi) {
                        stats.pairs_emitted += 1;
                        emit(lo, hi);
                    }
                }
                if win_buf.len() >= eff_win {
                    win_buf.pop_front();
                }
                win_buf.push_back(rid);
            }
        }
        group.clear();
        *group_len = 0;
    };

    while let Some(Reverse((k, rid, r_idx))) = heap.pop() {
        if let Some((nk, nrid)) = read_snm_entry(&mut readers[r_idx])? {
            heap.push(Reverse((nk, nrid, r_idx)));
        }
        if cur_key.as_deref() != Some(k.as_str()) {
            flush_group(&mut cur_group, &mut cur_group_len);
            cur_key = Some(k);
        }
        cur_group_len += 1;
        if cur_group_len <= max_block_size {
            cur_group.push(rid);
        } else if !cur_group.is_empty() {
            cur_group.clear();
        }
    }
    flush_group(&mut cur_group, &mut cur_group_len);
    if kept_pos >= 2 {
        stats.blocks_total = 1;
    }

    Ok((stats, PassSignature::Snm { rank, window }))
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn read_snm_entry<R: Read>(r: &mut R) -> io::Result<Option<(String, u32)>> {
    let mut len_buf = [0u8; 4];
    match r.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let klen = u32::from_le_bytes(len_buf) as usize;
    let mut kbuf = vec![0u8; klen];
    r.read_exact(&mut kbuf)?;
    let mut rid_buf = [0u8; 4];
    r.read_exact(&mut rid_buf)?;
    let key = String::from_utf8(kbuf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid UTF-8 in SNM run: {e}")))?;
    Ok(Some((key, u32::from_le_bytes(rid_buf))))
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn reduce_snm_runs(
    dir: &std::path::Path,
    mut run_paths: Vec<PathBuf>,
    max_fanin: usize,
) -> io::Result<Vec<PathBuf>> {
    let fanin = max_fanin.max(2);
    let mut merge_round = 0usize;
    while run_paths.len() > fanin {
        let mut next_paths = Vec::with_capacity(run_paths.len().div_ceil(fanin));
        for (chunk_idx, chunk) in run_paths.chunks(fanin).enumerate() {
            let merged_path = dir.join(format!("merge_r{merge_round:03}_{chunk_idx:05}.bin"));
            merge_snm_run_files(chunk, &merged_path)?;
            for old in chunk {
                let _ = fs::remove_file(old);
            }
            next_paths.push(merged_path);
        }
        run_paths = next_paths;
        merge_round += 1;
    }
    Ok(run_paths)
}

#[cfg(not(target_family = "wasm"))]
#[expect(clippy::cast_possible_truncation, reason = "SNM blocking key byte lengths fit in u32")]
pub(crate) fn merge_snm_run_files(inputs: &[PathBuf], out_path: &std::path::Path) -> io::Result<()> {
    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(inputs.len());
    let mut heap: BinaryHeap<Reverse<(String, u32, usize)>> = BinaryHeap::with_capacity(inputs.len());
    for (idx, p) in inputs.iter().enumerate() {
        let mut r = BufReader::with_capacity(32 * 1024, File::open(p)?);
        if let Some((k, rid)) = read_snm_entry(&mut r)? {
            heap.push(Reverse((k, rid, idx)));
        }
        readers.push(r);
    }
    let mut w = BufWriter::with_capacity(64 * 1024, File::create(out_path)?);
    while let Some(Reverse((k, rid, r_idx))) = heap.pop() {
        let kb = k.as_bytes();
        w.write_all(&(kb.len() as u32).to_le_bytes())?;
        w.write_all(kb)?;
        w.write_all(&rid.to_le_bytes())?;
        if let Some((nk, nrid)) = read_snm_entry(&mut readers[r_idx])? {
            heap.push(Reverse((nk, nrid, r_idx)));
        }
    }
    w.flush()
}

#[expect(clippy::too_many_arguments, reason = "internal pass helper passes LSH hyperparameters and blocking context")]
#[cfg_attr(
    target_family = "wasm",
    expect(clippy::unnecessary_wraps, reason = "disk-spilling I/O errors only occur on non-wasm targets")
)]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
fn run_lsh_pass<F>(
    table: &RecordTable,
    name: &str,
    column: &str,
    normalizer: crate::normalize::NormalizeMode,
    num_hashes: usize,
    bands: usize,
    shingle_k: usize,
    max_block_size: usize,
    stop_tokens: &[String],
    cfg: &BlockingConfig,
    norm_cols: Option<&NormalizedColumns>,
    prior_sigs: &[PassSignature],
    emit: &mut F,
) -> io::Result<(PassBlockStats, PassSignature)>
where
    F: FnMut(RecordId, RecordId),
{
    let n = table.len();
    let mut stats = PassBlockStats { pass_name: name.to_string(), ..PassBlockStats::default() };
    let mut all_hashes = vec![0u64; n.saturating_mul(bands)];

    let src = resolve_field_source(table, norm_cols, column, normalizer);
    if matches!(src, FieldSource::Missing) {
        return Ok((stats, PassSignature::Lsh { bands, hashes: all_hashes }));
    }

    match src {
        FieldSource::PreNorm(col) => {
            for r in 0..n {
                let filtered = strip_stop_tokens(col.get(r), stop_tokens);
                let bh = minhash_band_hashes(&filtered, num_hashes, bands, shingle_k);
                if bh.len() == bands {
                    all_hashes[r * bands..(r + 1) * bands].copy_from_slice(&bh);
                }
            }
        }
        FieldSource::Raw(ci, nm) => {
            for r in 0..n {
                let norm = normalize_value_cow(table.get(RecordId(r as u32), ci), nm);
                let filtered = strip_stop_tokens(&norm, stop_tokens);
                let bh = minhash_band_hashes(&filtered, num_hashes, bands, shingle_k);
                if bh.len() == bands {
                    all_hashes[r * bands..(r + 1) * bands].copy_from_slice(&bh);
                }
            }
        }
        FieldSource::Missing => {}
    }

    let estimated_bytes = n.saturating_mul(16).saturating_mul(2);
    let use_spill = should_spill(estimated_bytes, cfg);

    // Process band by band with canonical inter-band dedup (emit in band `b` iff no band `< b` already matched).
    let mut skew_dropped_bits = vec![0u64; n.div_ceil(64)];
    for band in 0..bands {
        #[cfg(not(target_family = "wasm"))]
        if use_spill {
            let partitions = choose_partition_count(estimated_bytes, cfg.memory_budget_bytes);
            stats.spilled_to_disk = true;
            stats.spill_partitions = stats.spill_partitions.max(partitions);
            let mut spill = SpillPartitions::create(partitions, cfg.spill_dir.as_deref())?;
            for r in 0..n {
                let h = all_hashes[r * bands + band];
                if h != 0 {
                    spill.push(h, r as u32)?;
                }
            }
            spill.flush_all()?;
            for p in 0..partitions {
                let mut entries = spill.read_partition(p)?;
                entries.sort_unstable();
                emit_lsh_band_entries(
                    table,
                    &entries,
                    band,
                    bands,
                    max_block_size,
                    cfg.link_mode,
                    prior_sigs,
                    &mut all_hashes,
                    &mut skew_dropped_bits,
                    &mut stats,
                    emit,
                );
            }
            continue;
        }

        let _ = use_spill;
        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(n);
        for r in 0..n {
            let h = all_hashes[r * bands + band];
            if h != 0 {
                entries.push((h, r as u32));
            }
        }
        entries.sort_unstable();
        emit_lsh_band_entries(
            table,
            &entries,
            band,
            bands,
            max_block_size,
            cfg.link_mode,
            prior_sigs,
            &mut all_hashes,
            &mut skew_dropped_bits,
            &mut stats,
            emit,
        );
    }

    Ok((stats, PassSignature::Lsh { bands, hashes: all_hashes }))
}

#[expect(clippy::too_many_arguments, reason = "internal LSH band emitter passes band dedup context")]
fn emit_lsh_band_entries<F>(
    table: &RecordTable,
    entries: &[(u64, u32)],
    band: usize,
    bands: usize,
    max_block_size: usize,
    link_mode: LinkMode,
    prior_sigs: &[PassSignature],
    all_hashes: &mut [u64],
    skew_dropped_bits: &mut [u64],
    stats: &mut PassBlockStats,
    emit: &mut F,
) where
    F: FnMut(RecordId, RecordId),
{
    let mut i = 0usize;
    while i < entries.len() {
        let key = entries[i].0;
        let mut j = i + 1;
        while j < entries.len() && entries[j].0 == key {
            j += 1;
        }
        let block_len = j - i;
        if block_len >= 2 {
            stats.blocks_total += 1;
            if block_len > max_block_size {
                stats.blocks_skipped_skew += 1;
                for &(_, rid) in &entries[i..j] {
                    let ru = rid as usize;
                    all_hashes[ru * bands + band] = 0;
                    let mask = 1u64 << (ru & 63);
                    if (skew_dropped_bits[ru >> 6] & mask) == 0 {
                        skew_dropped_bits[ru >> 6] |= mask;
                        stats.records_dropped_skew += 1;
                    }
                }
            } else {
                for p in i..j {
                    let a = RecordId(entries[p].1);
                    let ia = a.as_usize();
                    for &(_, b_raw) in &entries[(p + 1)..j] {
                        let b = RecordId(b_raw);
                        if a == b {
                            continue;
                        }
                        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                        let ib = b.as_usize();
                        // Canonical inter-band dedup: skip if an earlier band `< band` had identical non-zero hash
                        let mut dup_earlier_band = false;
                        for prev_b in 0..band {
                            let ha = all_hashes[ia * bands + prev_b];
                            if ha != 0 && ha == all_hashes[ib * bands + prev_b] {
                                dup_earlier_band = true;
                                break;
                            }
                        }
                        if dup_earlier_band {
                            continue;
                        }
                        stats.pairs_raw += 1;
                        if link_allowed(table, link_mode, lo, hi) && !already_emitted(prior_sigs, lo, hi) {
                            stats.pairs_emitted += 1;
                            emit(lo, hi);
                        }
                    }
                }
            }
        }
        i = j;
    }
}

fn should_spill(estimated_bytes: usize, cfg: &BlockingConfig) -> bool {
    #[cfg(target_family = "wasm")]
    {
        let _ = (estimated_bytes, cfg);
        false
    }
    #[cfg(not(target_family = "wasm"))]
    {
        cfg.force_external_spill || estimated_bytes > cfg.memory_budget_bytes
    }
}

/// Adaptive power-of-two partition count up to 1024 (scales to 1B+ rows under bounded RAM).
#[cfg(not(target_family = "wasm"))]
pub(crate) fn choose_partition_count(estimated_bytes: usize, budget: usize) -> usize {
    let target = (budget / 4).max(4096);
    let parts = estimated_bytes.div_ceil(target).clamp(4, 1024);
    parts.next_power_of_two().min(1024)
}

#[cfg(not(target_family = "wasm"))]
static SPILL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Maximum simultaneous open writer files in `SpillPartitions` so even 1024 logical partitions
/// never exhaust OS file descriptor limits (e.g. Linux `ulimit -n 1024`).
#[cfg(not(target_family = "wasm"))]
const MAX_OPEN_SPILL_FDS: usize = 128;

/// Hash-partitioned external-memory spill store for `(key_hash: u64, rec_id: u32)` tuples (12 bytes/entry).
/// Supports up to 1024+ logical partitions while capping simultaneous open FDs at 128 via automatic
/// two-level fan-out when `count > MAX_OPEN_SPILL_FDS`. Automatically removes its temporary directory on drop.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct SpillPartitions {
    dir: PathBuf,
    logical_count: usize,
    fanout: usize,
    coarse_paths: Vec<PathBuf>,
    writers: Vec<BufWriter<File>>,
    fine_paths: Vec<PathBuf>,
}

#[cfg(not(target_family = "wasm"))]
impl SpillPartitions {
    pub(crate) fn create(count: usize, base_dir: Option<&std::path::Path>) -> io::Result<Self> {
        let logical_count = count.next_power_of_two().max(2);
        let fanout = if logical_count <= MAX_OPEN_SPILL_FDS { 1 } else { logical_count / MAX_OPEN_SPILL_FDS };
        let coarse_count = logical_count / fanout;

        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = base_dir.map_or_else(std::env::temp_dir, std::path::Path::to_path_buf);
        let dir = root.join(format!("rmatch_spill_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let mut coarse_paths = Vec::with_capacity(coarse_count);
        let mut writers = Vec::with_capacity(coarse_count);
        let buf_cap = if coarse_count >= 64 { 16 * 1024 } else { 32 * 1024 };
        for p in 0..coarse_count {
            let path = dir.join(format!("part_{p:04}.bin"));
            let file = File::create(&path)?;
            coarse_paths.push(path);
            writers.push(BufWriter::with_capacity(buf_cap, file));
        }
        Ok(Self { dir, logical_count, fanout, coarse_paths, writers, fine_paths: Vec::new() })
    }

    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "power-of-two partition mask uses only the low hash bits")]
    pub(crate) fn push(&mut self, key_hash: u64, rec_id: u32) -> io::Result<()> {
        let part = (key_hash as usize) & (self.writers.len() - 1);
        let mut buf = [0u8; 12];
        buf[0..8].copy_from_slice(&key_hash.to_le_bytes());
        buf[8..12].copy_from_slice(&rec_id.to_le_bytes());
        self.writers[part].write_all(&buf)
    }

    #[expect(clippy::cast_possible_truncation, reason = "power-of-two sub-partition mask uses only low hash bits")]
    pub(crate) fn flush_all(&mut self) -> io::Result<()> {
        for w in &mut self.writers {
            w.flush()?;
        }
        self.writers.clear();

        if self.fanout == 1 {
            self.fine_paths = self.coarse_paths.clone();
            return Ok(());
        }

        // Second-level fan-out: split each coarse partition into `self.fanout` fine partitions
        let coarse_count = self.coarse_paths.len();
        let shift = coarse_count.trailing_zeros();
        let fine_mask = self.fanout - 1;
        let mut fine_paths = Vec::with_capacity(self.logical_count);
        for (c_idx, c_path) in self.coarse_paths.iter().enumerate() {
            let mut sub_writers = Vec::with_capacity(self.fanout);
            for f in 0..self.fanout {
                let p_idx = c_idx * self.fanout + f;
                let fp = self.dir.join(format!("fine_{p_idx:04}.bin"));
                sub_writers.push(BufWriter::with_capacity(16 * 1024, File::create(&fp)?));
                fine_paths.push(fp);
            }
            let file = File::open(c_path)?;
            let mut r = BufReader::with_capacity(64 * 1024, file);
            let mut buf = [0u8; 12];
            loop {
                match r.read_exact(&mut buf) {
                    Ok(()) => {
                        let h = u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]]);
                        let sub = ((h >> shift) as usize) & fine_mask;
                        sub_writers[sub].write_all(&buf)?;
                    }
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(e),
                }
            }
            for w in &mut sub_writers {
                w.flush()?;
            }
            drop(sub_writers);
            drop(r);
            let _ = fs::remove_file(c_path);
        }
        self.fine_paths = fine_paths;
        Ok(())
    }

    pub(crate) fn partition_count(&self) -> usize {
        self.logical_count
    }

    pub(crate) fn read_partition(&self, part: usize) -> io::Result<Vec<(u64, u32)>> {
        let path = if self.fine_paths.is_empty() { &self.coarse_paths[part] } else { &self.fine_paths[part] };
        let file = File::open(path)?;
        let byte_len = usize::try_from(file.metadata()?.len()).unwrap_or(0);
        let mut out = Vec::with_capacity(byte_len / 12);
        let mut r = BufReader::with_capacity(64 * 1024, file);
        let mut buf = [0u8; 12];
        loop {
            match r.read_exact(&mut buf) {
                Ok(()) => {
                    let h = u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]]);
                    let id = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                    out.push((h, id));
                }
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for SpillPartitions {
    fn drop(&mut self) {
        self.writers.clear();
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Helper to build a frequency map of `(key_hash -> count)` for diagnostics or quick inspection.
#[must_use]
pub fn count_block_distribution(pairs: &[(u64, u32)]) -> FastMap<u64, u32> {
    let mut map = FastMap::default();
    for &(h, _) in pairs {
        *map.entry(h).or_insert(0) += 1;
    }
    map
}

#[cfg(not(target_family = "wasm"))]
const PAR_BUCKETS: usize = 64;

#[cfg(not(target_family = "wasm"))]
type BucketSlot = std::sync::Mutex<Option<Vec<(u64, u32)>>>;

#[cfg(not(target_family = "wasm"))]
#[inline]
const fn bucket_of_hash(h: u64) -> usize {
    (h.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

#[cfg(not(target_family = "wasm"))]
struct BucketScoreOut {
    blocks_total: u64,
    blocks_skipped_skew: u64,
    records_dropped_skew: u64,
    pairs_raw: u64,
    pairs_emitted: u64,
    skipped_rids: Vec<u32>,
    scored: Vec<ScoredPair>,
}

/// Multi-threaded spilled partition scoring under `--memory-budget-mb` (scores independent spill
/// partitions in parallel while keeping total in-flight partition memory bounded by budget).
#[cfg(not(target_family = "wasm"))]
#[expect(clippy::too_many_lines, reason = "spilled parallel scorer dispatches Equi, SNM, and LSH passes in one loop")]
#[expect(clippy::many_single_char_names, reason = "short index variables match standard algorithm notation")]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices and SNM ranks fit in u32")]
fn score_candidate_pairs_spilled_parallel(
    table: &RecordTable,
    model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    tf_table: &TfTable,
    cfg: &BlockingConfig,
    threads: usize,
) -> io::Result<(BlockingStats, Vec<ScoredPair>)> {
    let n = table.len();
    let scorer = CompiledScorer::compile(model);
    let mut stats = BlockingStats::default();
    let mut scored_pairs: Vec<ScoredPair> = Vec::new();
    let mut prior_sigs: Vec<PassSignature> = Vec::with_capacity(model.blocking.len());

    let estimated_bytes = n.saturating_mul(16).saturating_mul(2);
    let partitions = choose_partition_count(estimated_bytes, cfg.memory_budget_bytes);
    let est_part_bytes = (estimated_bytes / partitions.max(1)).max(4096);
    // Bound concurrent worker count so simultaneous in-flight partitions stay under memory_budget_bytes
    let max_concurrent = (cfg.memory_budget_bytes / est_part_bytes.saturating_mul(2).max(1)).clamp(1, threads);

    for rule in &model.blocking {
        match rule {
            BlockingRule::Equi { name, fields, max_block_size } => {
                let sources: Vec<FieldSource<'_>> = fields
                    .iter()
                    .map(|f| resolve_field_source(table, Some(norm_cols), &f.column, f.normalizer))
                    .collect();
                let mut rec_keys = vec![0u64; n];
                let mut pass_stats = PassBlockStats {
                    pass_name: name.clone(),
                    spilled_to_disk: true,
                    spill_partitions: partitions,
                    ..PassBlockStats::default()
                };
                let mut spill = SpillPartitions::create(partitions, cfg.spill_dir.as_deref())?;
                for (r, slot) in rec_keys.iter_mut().enumerate() {
                    if let Some(h) = equi_key_from_sources(fields, &sources, table, r) {
                        *slot = h;
                        spill.push(h, r as u32)?;
                    }
                }
                spill.flush_all()?;
                let p_count = spill.partition_count();
                let next_p = AtomicUsize::new(0);
                let results: Vec<std::sync::Mutex<Option<io::Result<BucketScoreOut>>>> =
                    (0..p_count).map(|_| std::sync::Mutex::new(None)).collect();
                let spill_ref = &spill;
                let prior_ref = &prior_sigs;
                let scorer_ref = &scorer;

                std::thread::scope(|s| {
                    for _ in 0..max_concurrent {
                        let next_ref = &next_p;
                        let res_ref = &results;
                        s.spawn(move || {
                            loop {
                                let p = next_ref.fetch_add(1, Ordering::Relaxed);
                                if p >= p_count {
                                    break;
                                }
                                let outcome = spill_ref.read_partition(p).map(|mut entries| {
                                    entries.sort_unstable();
                                    let mut out = BucketScoreOut {
                                        blocks_total: 0,
                                        blocks_skipped_skew: 0,
                                        records_dropped_skew: 0,
                                        pairs_raw: 0,
                                        pairs_emitted: 0,
                                        skipped_rids: Vec::new(),
                                        scored: Vec::new(),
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
                                                for &(_, rid) in &entries[i..j] {
                                                    out.skipped_rids.push(rid);
                                                }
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
                                                        if link_allowed(table, cfg.link_mode, lo, hi)
                                                            && !already_emitted(prior_ref, lo, hi)
                                                        {
                                                            out.pairs_emitted += 1;
                                                            if let Some(sp) = scorer_ref.score_pair_thresholded(
                                                                model, norm_cols, tf_table, lo, hi,
                                                            ) {
                                                                out.scored.push(sp);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        i = j;
                                    }
                                    out
                                });
                                *res_ref[p].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(outcome);
                            }
                        });
                    }
                });

                for slot in results {
                    if let Some(res) = slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
                        let out = res?;
                        pass_stats.blocks_total += out.blocks_total;
                        pass_stats.blocks_skipped_skew += out.blocks_skipped_skew;
                        pass_stats.records_dropped_skew += out.records_dropped_skew;
                        pass_stats.pairs_raw += out.pairs_raw;
                        pass_stats.pairs_emitted += out.pairs_emitted;
                        for rid in out.skipped_rids {
                            rec_keys[rid as usize] = 0;
                        }
                        scored_pairs.extend(out.scored);
                    }
                }
                stats.total_pairs_emitted += pass_stats.pairs_emitted;
                stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
                record_skew_warning(&mut stats, &pass_stats, n);
                stats.passes.push(pass_stats);
                prior_sigs.push(PassSignature::Equi(rec_keys));
            }
            BlockingRule::SortedNeighborhood { name, column, normalizer, window, max_block_size, stop_tokens } => {
                let (pass_stats, sig) = run_snm_pass(
                    table,
                    name,
                    column,
                    *normalizer,
                    *window,
                    *max_block_size,
                    stop_tokens,
                    cfg,
                    Some(norm_cols),
                    &prior_sigs,
                    &mut |a, b| {
                        if let Some(sp) = scorer.score_pair_thresholded(model, norm_cols, tf_table, a, b) {
                            scored_pairs.push(sp);
                        }
                    },
                )?;
                stats.total_pairs_emitted += pass_stats.pairs_emitted;
                stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
                record_skew_warning(&mut stats, &pass_stats, n);
                stats.passes.push(pass_stats);
                prior_sigs.push(sig);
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
                let mut pass_stats = PassBlockStats {
                    pass_name: name.clone(),
                    spilled_to_disk: true,
                    spill_partitions: partitions,
                    ..PassBlockStats::default()
                };
                let mut all_hashes = vec![0u64; n.saturating_mul(*bands)];
                let src = resolve_field_source(table, Some(norm_cols), column, *normalizer);
                if !matches!(src, FieldSource::Missing) && *bands > 0 {
                    for r in 0..n {
                        let bh = match src {
                            FieldSource::PreNorm(col) => {
                                let f = strip_stop_tokens(col.get(r), stop_tokens);
                                minhash_band_hashes(&f, *num_hashes, *bands, *shingle_k)
                            }
                            FieldSource::Raw(ci, nm) => {
                                let norm = normalize_value_cow(table.get(RecordId(r as u32), ci), nm);
                                let f = strip_stop_tokens(&norm, stop_tokens);
                                minhash_band_hashes(&f, *num_hashes, *bands, *shingle_k)
                            }
                            FieldSource::Missing => Vec::new(),
                        };
                        if bh.len() == *bands {
                            all_hashes[r * *bands..(r + 1) * *bands].copy_from_slice(&bh);
                        }
                    }

                    for band in 0..*bands {
                        let mut spill = SpillPartitions::create(partitions, cfg.spill_dir.as_deref())?;
                        for r in 0..n {
                            let h = all_hashes[r * *bands + band];
                            if h != 0 {
                                spill.push(h, r as u32)?;
                            }
                        }
                        spill.flush_all()?;
                        let p_count = spill.partition_count();
                        let next_p = AtomicUsize::new(0);
                        let results: Vec<std::sync::Mutex<Option<io::Result<BucketScoreOut>>>> =
                            (0..p_count).map(|_| std::sync::Mutex::new(None)).collect();
                        let spill_ref = &spill;
                        let prior_ref = &prior_sigs;
                        let hashes_ref: &[u64] = &all_hashes;
                        let scorer_ref = &scorer;

                        std::thread::scope(|s| {
                            for _ in 0..max_concurrent {
                                let next_ref = &next_p;
                                let res_ref = &results;
                                s.spawn(move || {
                                    loop {
                                        let p = next_ref.fetch_add(1, Ordering::Relaxed);
                                        if p >= p_count {
                                            break;
                                        }
                                        let outcome = spill_ref.read_partition(p).map(|mut entries| {
                                            entries.sort_unstable();
                                            let mut out = BucketScoreOut {
                                                blocks_total: 0,
                                                blocks_skipped_skew: 0,
                                                records_dropped_skew: 0,
                                                pairs_raw: 0,
                                                pairs_emitted: 0,
                                                skipped_rids: Vec::new(),
                                                scored: Vec::new(),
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
                                                        for &(_, rid) in &entries[i..j] {
                                                            out.skipped_rids.push(rid);
                                                        }
                                                    } else {
                                                        for a_i in i..j {
                                                            let a = RecordId(entries[a_i].1);
                                                            let ia = a.as_usize();
                                                            for &(_, b_raw) in &entries[(a_i + 1)..j] {
                                                                let b = RecordId(b_raw);
                                                                if a == b {
                                                                    continue;
                                                                }
                                                                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                                                                let ib = b.as_usize();
                                                                let mut dup_earlier = false;
                                                                for prev_b in 0..band {
                                                                    let ha = hashes_ref[ia * *bands + prev_b];
                                                                    if ha != 0 && ha == hashes_ref[ib * *bands + prev_b]
                                                                    {
                                                                        dup_earlier = true;
                                                                        break;
                                                                    }
                                                                }
                                                                if dup_earlier {
                                                                    continue;
                                                                }
                                                                out.pairs_raw += 1;
                                                                if link_allowed(table, cfg.link_mode, lo, hi)
                                                                    && !already_emitted(prior_ref, lo, hi)
                                                                {
                                                                    out.pairs_emitted += 1;
                                                                    if let Some(sp) = scorer_ref.score_pair_thresholded(
                                                                        model, norm_cols, tf_table, lo, hi,
                                                                    ) {
                                                                        out.scored.push(sp);
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                i = j;
                                            }
                                            out
                                        });
                                        *res_ref[p].lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                                            Some(outcome);
                                    }
                                });
                            }
                        });

                        for slot in results {
                            if let Some(res) = slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
                                let out = res?;
                                pass_stats.blocks_total += out.blocks_total;
                                pass_stats.blocks_skipped_skew += out.blocks_skipped_skew;
                                pass_stats.pairs_raw += out.pairs_raw;
                                pass_stats.pairs_emitted += out.pairs_emitted;
                                for rid in out.skipped_rids {
                                    all_hashes[rid as usize * *bands + band] = 0;
                                }
                                scored_pairs.extend(out.scored);
                            }
                        }
                    }
                    // Deduplicate skew-dropped record count across bands so telemetry stays <= 100%.
                    let mut dropped_unique = 0u64;
                    for r in 0..n {
                        let base = r * *bands;
                        let mut any_dropped = false;
                        let mut any_kept = false;
                        for b in 0..*bands {
                            if all_hashes[base + b] == 0 {
                                any_dropped = true;
                            } else {
                                any_kept = true;
                            }
                        }
                        if any_dropped && !any_kept && pass_stats.blocks_skipped_skew > 0 {
                            dropped_unique += 1;
                        }
                    }
                    pass_stats.records_dropped_skew = dropped_unique;
                }
                stats.total_pairs_emitted += pass_stats.pairs_emitted;
                stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
                record_skew_warning(&mut stats, &pass_stats, n);
                stats.passes.push(pass_stats);
                prior_sigs.push(PassSignature::Lsh { bands: *bands, hashes: all_hashes });
            }
        }
    }

    Ok((stats, scored_pairs))
}

#[cfg(not(target_family = "wasm"))]
fn score_candidate_pairs_parallel_impl(
    table: &RecordTable,
    model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    tf_table: &TfTable,
    cfg: &BlockingConfig,
    _review_f32: f32,
    threads: usize,
) -> (BlockingStats, Vec<ScoredPair>) {
    let n = table.len();
    let scorer = CompiledScorer::compile(model);
    let mut stats = BlockingStats::default();
    let mut scored_pairs: Vec<ScoredPair> = Vec::new();
    let mut prior_sigs: Vec<PassSignature> = Vec::with_capacity(model.blocking.len());

    for rule in &model.blocking {
        let (pass_stats, sig, pass_scored) = match rule {
            BlockingRule::Equi { name, fields, max_block_size } => run_equi_pass_parallel_score(
                table,
                model,
                &scorer,
                norm_cols,
                tf_table,
                name,
                fields,
                *max_block_size,
                cfg.link_mode,
                &prior_sigs,
                threads,
            ),
            BlockingRule::SortedNeighborhood { name, column, normalizer, window, max_block_size, stop_tokens } => {
                run_snm_pass_parallel_score(
                    table,
                    model,
                    &scorer,
                    norm_cols,
                    tf_table,
                    name,
                    column,
                    *normalizer,
                    *window,
                    *max_block_size,
                    stop_tokens,
                    cfg.link_mode,
                    &prior_sigs,
                    threads,
                )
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
            } => run_lsh_pass_parallel_score(
                table,
                model,
                &scorer,
                norm_cols,
                tf_table,
                name,
                column,
                *normalizer,
                *num_hashes,
                *bands,
                *shingle_k,
                *max_block_size,
                stop_tokens,
                cfg.link_mode,
                &prior_sigs,
                threads,
            ),
        };
        stats.total_pairs_emitted += pass_stats.pairs_emitted;
        stats.total_blocks_skipped_skew += pass_stats.blocks_skipped_skew;
        record_skew_warning(&mut stats, &pass_stats, n);
        stats.passes.push(pass_stats);
        prior_sigs.push(sig);
        scored_pairs.extend(pass_scored);
    }

    (stats, scored_pairs)
}

#[cfg(not(target_family = "wasm"))]
#[expect(clippy::too_many_lines, reason = "4-phase parallel equi-blocking keeps partition and merge stages together")]
#[expect(
    clippy::too_many_arguments,
    reason = "internal parallel pass helper takes precomputed scorer and blocking inputs"
)]
#[expect(clippy::many_single_char_names, reason = "short index variables match standard algorithm notation")]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
fn run_equi_pass_parallel_score(
    table: &RecordTable,
    model: &ModelSpec,
    scorer: &CompiledScorer,
    norm_cols: &NormalizedColumns,
    tf_table: &TfTable,
    name: &str,
    fields: &[BlockingField],
    max_block_size: usize,
    link_mode: LinkMode,
    prior_sigs: &[PassSignature],
    threads: usize,
) -> (PassBlockStats, PassSignature, Vec<ScoredPair>) {
    let n = table.len();
    let sources: Vec<FieldSource<'_>> =
        fields.iter().map(|f| resolve_field_source(table, Some(norm_cols), &f.column, f.normalizer)).collect();
    let mut rec_keys = vec![0u64; n];
    let chunk = n.div_ceil(threads).max(1);

    // Phase 1: Parallel key hashing + thread-local 64-bucket radix scatter
    let mut thread_buckets: Vec<Vec<Vec<(u64, u32)>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for (t_idx, key_slice) in rec_keys.chunks_mut(chunk).enumerate() {
            let start = t_idx * chunk;
            let srcs = &sources;
            handles.push(s.spawn(move || {
                let mut local: Vec<Vec<(u64, u32)>> = (0..PAR_BUCKETS).map(|_| Vec::new()).collect();
                for (offset, slot) in key_slice.iter_mut().enumerate() {
                    let r = start + offset;
                    if let Some(h) = equi_key_from_sources(fields, srcs, table, r) {
                        *slot = h;
                        local[bucket_of_hash(h)].push((h, r as u32));
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(v) => v,
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });

    // Phase 2: Coalesce into 64 contiguous buckets and release thread-local buffers immediately
    let mut buckets: Vec<Vec<(u64, u32)>> = Vec::with_capacity(PAR_BUCKETS);
    for b in 0..PAR_BUCKETS {
        let cap: usize = thread_buckets.iter().map(|tb| tb[b].len()).sum();
        let mut merged = Vec::with_capacity(cap);
        for tb in &mut thread_buckets {
            merged.extend_from_slice(&tb[b]);
            tb[b] = Vec::new();
        }
        buckets.push(merged);
    }
    drop(thread_buckets);

    // Phase 3: Work-stealing parallel bucket sort + skew guard + canonical dedup + Fellegi-Sunter scoring
    let next_bucket = AtomicUsize::new(0);
    let mut bucket_slots: Vec<BucketSlot> = buckets.into_iter().map(|v| std::sync::Mutex::new(Some(v))).collect();
    let results: Vec<std::sync::Mutex<Option<BucketScoreOut>>> =
        (0..PAR_BUCKETS).map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..threads {
            let next_ref = &next_bucket;
            let slots_ref = &bucket_slots;
            let res_ref = &results;
            s.spawn(move || {
                loop {
                    let b = next_ref.fetch_add(1, Ordering::Relaxed);
                    if b >= PAR_BUCKETS {
                        break;
                    }
                    let mut entries = slots_ref[b]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take()
                        .unwrap_or_default();
                    entries.sort_unstable();
                    let mut out = BucketScoreOut {
                        blocks_total: 0,
                        blocks_skipped_skew: 0,
                        records_dropped_skew: 0,
                        pairs_raw: 0,
                        pairs_emitted: 0,
                        skipped_rids: Vec::new(),
                        scored: Vec::new(),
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
                            if block_len > max_block_size {
                                out.blocks_skipped_skew += 1;
                                out.records_dropped_skew += block_len as u64;
                                for &(_, rid) in &entries[i..j] {
                                    out.skipped_rids.push(rid);
                                }
                            } else {
                                for p in i..j {
                                    let a = RecordId(entries[p].1);
                                    for &(_, b_raw) in &entries[(p + 1)..j] {
                                        let b = RecordId(b_raw);
                                        if a == b {
                                            continue;
                                        }
                                        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                                        out.pairs_raw += 1;
                                        if link_allowed(table, link_mode, lo, hi)
                                            && !already_emitted(prior_sigs, lo, hi)
                                        {
                                            out.pairs_emitted += 1;
                                            if let Some(sp) =
                                                scorer.score_pair_thresholded(model, norm_cols, tf_table, lo, hi)
                                            {
                                                out.scored.push(sp);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        i = j;
                    }
                    *res_ref[b].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(out);
                }
            });
        }
    });
    bucket_slots.clear();

    // Phase 4: Deterministic merge by bucket order 0..PAR_BUCKETS
    let mut stats = PassBlockStats { pass_name: name.to_string(), ..PassBlockStats::default() };
    let mut all_scored = Vec::new();
    for slot in results {
        if let Some(out) = slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
            stats.blocks_total += out.blocks_total;
            stats.blocks_skipped_skew += out.blocks_skipped_skew;
            stats.records_dropped_skew += out.records_dropped_skew;
            stats.pairs_raw += out.pairs_raw;
            stats.pairs_emitted += out.pairs_emitted;
            for rid in out.skipped_rids {
                rec_keys[rid as usize] = 0;
            }
            all_scored.extend(out.scored);
        }
    }

    (stats, PassSignature::Equi(rec_keys), all_scored)
}

#[cfg(not(target_family = "wasm"))]
#[expect(
    clippy::too_many_lines,
    reason = "parallel SNM pass keeps sorting, rank building, and windowed scoring cohesive"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal parallel pass helper takes precomputed scorer and blocking inputs"
)]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices and SNM ranks fit in u32")]
fn run_snm_pass_parallel_score(
    table: &RecordTable,
    model: &ModelSpec,
    scorer: &CompiledScorer,
    norm_cols: &NormalizedColumns,
    tf_table: &TfTable,
    name: &str,
    column: &str,
    normalizer: crate::normalize::NormalizeMode,
    window: usize,
    max_block_size: usize,
    stop_tokens: &[String],
    link_mode: LinkMode,
    prior_sigs: &[PassSignature],
    threads: usize,
) -> (PassBlockStats, PassSignature, Vec<ScoredPair>) {
    let n = table.len();
    let mut stats = PassBlockStats { pass_name: name.to_string(), ..PassBlockStats::default() };
    let mut rank = vec![u32::MAX; n];
    let src = resolve_field_source(table, Some(norm_cols), column, normalizer);
    if matches!(src, FieldSource::Missing) {
        return (stats, PassSignature::Snm { rank, window }, Vec::new());
    }

    let mut kept: Vec<u32> = Vec::with_capacity(n);
    if let FieldSource::PreNorm(col) = src
        && stop_tokens.is_empty()
    {
        let mut rids: Vec<u32> = (0..n as u32).filter(|&r| !col.get(r as usize).is_empty()).collect();
        rids.sort_unstable_by(|&a, &b| col.get(a as usize).cmp(col.get(b as usize)).then_with(|| a.cmp(&b)));
        let mut i = 0usize;
        while i < rids.len() {
            let k_i = col.get(rids[i] as usize);
            let mut j = i + 1;
            while j < rids.len() && col.get(rids[j] as usize) == k_i {
                j += 1;
            }
            if j - i > max_block_size {
                stats.blocks_skipped_skew += 1;
                stats.records_dropped_skew += (j - i) as u64;
            } else {
                kept.extend_from_slice(&rids[i..j]);
            }
            i = j;
        }
    } else {
        let mut items: Vec<(String, u32)> = Vec::with_capacity(n);
        match src {
            FieldSource::PreNorm(col) => {
                for r in 0..n {
                    let norm = col.get(r);
                    if !norm.is_empty() {
                        let filtered = strip_stop_tokens(norm, stop_tokens);
                        if !filtered.is_empty() {
                            items.push((filtered.into_owned(), r as u32));
                        }
                    }
                }
            }
            FieldSource::Raw(ci, nm) => {
                for r in 0..n {
                    let norm = normalize_value_cow(table.get(RecordId(r as u32), ci), nm);
                    if !norm.is_empty() {
                        let filtered = strip_stop_tokens(&norm, stop_tokens);
                        if !filtered.is_empty() {
                            items.push((filtered.into_owned(), r as u32));
                        }
                    }
                }
            }
            FieldSource::Missing => {}
        }
        items.sort_unstable();

        let mut i = 0usize;
        while i < items.len() {
            let mut j = i + 1;
            while j < items.len() && items[j].0 == items[i].0 {
                j += 1;
            }
            if j - i > max_block_size {
                stats.blocks_skipped_skew += 1;
                stats.records_dropped_skew += (j - i) as u64;
            } else {
                for &(_, rid) in &items[i..j] {
                    kept.push(rid);
                }
            }
            i = j;
        }
    }

    if kept.len() >= 2 {
        stats.blocks_total = 1;
    }
    for (pos, &rid) in kept.iter().enumerate() {
        rank[rid as usize] = pos as u32;
    }

    let chunk = kept.len().div_ceil(threads).max(1);
    let partials: Vec<(u64, u64, Vec<ScoredPair>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let start = t * chunk;
            if start >= kept.len() {
                break;
            }
            let end_idx = (start + chunk).min(kept.len());
            let kept_ref = &kept;
            handles.push(s.spawn(move || {
                let mut pairs_raw = 0u64;
                let mut pairs_emitted = 0u64;
                let mut local_scored = Vec::new();
                for idx in start..end_idx {
                    let a = RecordId(kept_ref[idx]);
                    let w_end = (idx + 1).saturating_add(window).min(kept_ref.len());
                    for &other in &kept_ref[(idx + 1)..w_end] {
                        let b = RecordId(other);
                        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                        pairs_raw += 1;
                        if link_allowed(table, link_mode, lo, hi) && !already_emitted(prior_sigs, lo, hi) {
                            pairs_emitted += 1;
                            if let Some(sp) = scorer.score_pair_thresholded(model, norm_cols, tf_table, lo, hi) {
                                local_scored.push(sp);
                            }
                        }
                    }
                }
                (pairs_raw, pairs_emitted, local_scored)
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(v) => v,
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });

    let mut all_scored = Vec::new();
    for (pr, pe, sc) in partials {
        stats.pairs_raw += pr;
        stats.pairs_emitted += pe;
        all_scored.extend(sc);
    }

    (stats, PassSignature::Snm { rank, window }, all_scored)
}

#[cfg(not(target_family = "wasm"))]
#[expect(
    clippy::too_many_lines,
    reason = "parallel LSH pass keeps signature extraction and banded bucket scoring cohesive"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal parallel pass helper takes LSH parameters and precomputed scorer"
)]
#[expect(clippy::many_single_char_names, reason = "short index variables match standard algorithm notation")]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
fn run_lsh_pass_parallel_score(
    table: &RecordTable,
    model: &ModelSpec,
    scorer: &CompiledScorer,
    norm_cols: &NormalizedColumns,
    tf_table: &TfTable,
    name: &str,
    column: &str,
    normalizer: crate::normalize::NormalizeMode,
    num_hashes: usize,
    bands: usize,
    shingle_k: usize,
    max_block_size: usize,
    stop_tokens: &[String],
    link_mode: LinkMode,
    prior_sigs: &[PassSignature],
    threads: usize,
) -> (PassBlockStats, PassSignature, Vec<ScoredPair>) {
    let n = table.len();
    let mut stats = PassBlockStats { pass_name: name.to_string(), ..PassBlockStats::default() };
    let mut all_hashes = vec![0u64; n.saturating_mul(bands)];
    let src = resolve_field_source(table, Some(norm_cols), column, normalizer);
    if matches!(src, FieldSource::Missing) || bands == 0 {
        return (stats, PassSignature::Lsh { bands, hashes: all_hashes }, Vec::new());
    }

    // Parallel MinHash signature computation
    let chunk_recs = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (t_idx, hash_chunk) in all_hashes.chunks_mut(chunk_recs * bands).enumerate() {
            let start = t_idx * chunk_recs;
            let src_ref = &src;
            s.spawn(move || {
                let count = hash_chunk.len() / bands;
                for offset in 0..count {
                    let r = start + offset;
                    let bh = match src_ref {
                        FieldSource::PreNorm(col) => {
                            let f = strip_stop_tokens(col.get(r), stop_tokens);
                            minhash_band_hashes(&f, num_hashes, bands, shingle_k)
                        }
                        FieldSource::Raw(ci, nm) => {
                            let norm = normalize_value_cow(table.get(RecordId(r as u32), *ci), *nm);
                            let f = strip_stop_tokens(&norm, stop_tokens);
                            minhash_band_hashes(&f, num_hashes, bands, shingle_k)
                        }
                        FieldSource::Missing => Vec::new(),
                    };
                    if bh.len() == bands {
                        hash_chunk[offset * bands..(offset + 1) * bands].copy_from_slice(&bh);
                    }
                }
            });
        }
    });

    let mut all_scored = Vec::new();
    for band in 0..bands {
        let mut buckets: Vec<Vec<(u64, u32)>> = (0..PAR_BUCKETS).map(|_| Vec::new()).collect();
        for r in 0..n {
            let h = all_hashes[r * bands + band];
            if h != 0 {
                buckets[bucket_of_hash(h)].push((h, r as u32));
            }
        }

        let next_bucket = AtomicUsize::new(0);
        let bucket_slots: Vec<BucketSlot> = buckets.into_iter().map(|v| std::sync::Mutex::new(Some(v))).collect();
        let results: Vec<std::sync::Mutex<Option<BucketScoreOut>>> =
            (0..PAR_BUCKETS).map(|_| std::sync::Mutex::new(None)).collect();
        let hashes_ref: &[u64] = &all_hashes;

        std::thread::scope(|s| {
            for _ in 0..threads {
                let next_ref = &next_bucket;
                let slots_ref = &bucket_slots;
                let res_ref = &results;
                s.spawn(move || {
                    loop {
                        let b = next_ref.fetch_add(1, Ordering::Relaxed);
                        if b >= PAR_BUCKETS {
                            break;
                        }
                        let mut entries = slots_ref[b]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take()
                            .unwrap_or_default();
                        entries.sort_unstable();
                        let mut out = BucketScoreOut {
                            blocks_total: 0,
                            blocks_skipped_skew: 0,
                            records_dropped_skew: 0,
                            pairs_raw: 0,
                            pairs_emitted: 0,
                            skipped_rids: Vec::new(),
                            scored: Vec::new(),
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
                                if block_len > max_block_size {
                                    out.blocks_skipped_skew += 1;
                                    out.records_dropped_skew += block_len as u64;
                                    for &(_, rid) in &entries[i..j] {
                                        out.skipped_rids.push(rid);
                                    }
                                } else {
                                    for p in i..j {
                                        let a = RecordId(entries[p].1);
                                        let ia = a.as_usize();
                                        for &(_, b_raw) in &entries[(p + 1)..j] {
                                            let b = RecordId(b_raw);
                                            if a == b {
                                                continue;
                                            }
                                            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                                            let ib = b.as_usize();
                                            let mut dup_earlier_band = false;
                                            for prev_b in 0..band {
                                                let ha = hashes_ref[ia * bands + prev_b];
                                                if ha != 0 && ha == hashes_ref[ib * bands + prev_b] {
                                                    dup_earlier_band = true;
                                                    break;
                                                }
                                            }
                                            if dup_earlier_band {
                                                continue;
                                            }
                                            out.pairs_raw += 1;
                                            if link_allowed(table, link_mode, lo, hi)
                                                && !already_emitted(prior_sigs, lo, hi)
                                            {
                                                out.pairs_emitted += 1;
                                                if let Some(sp) =
                                                    scorer.score_pair_thresholded(model, norm_cols, tf_table, lo, hi)
                                                {
                                                    out.scored.push(sp);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            i = j;
                        }
                        *res_ref[b].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(out);
                    }
                });
            }
        });

        for slot in results {
            if let Some(out) = slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
                stats.blocks_total += out.blocks_total;
                stats.blocks_skipped_skew += out.blocks_skipped_skew;
                stats.pairs_raw += out.pairs_raw;
                stats.pairs_emitted += out.pairs_emitted;
                for rid in out.skipped_rids {
                    all_hashes[rid as usize * bands + band] = 0;
                }
                all_scored.extend(out.scored);
            }
        }
    }
    if stats.blocks_skipped_skew > 0 {
        let mut dropped_unique = 0u64;
        for r in 0..n {
            let base = r * bands;
            if (0..bands).all(|b| all_hashes[base + b] == 0) {
                dropped_unique += 1;
            }
        }
        stats.records_dropped_skew = dropped_unique;
    }

    (stats, PassSignature::Lsh { bands, hashes: all_hashes }, all_scored)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::normalize::NormalizeMode;

    fn sample_table() -> RecordTable {
        let mut t = RecordTable::new(vec!["name".into(), "city".into(), "iin".into()]);
        let s0 = t.intern_source("crm");
        let s1 = t.intern_source("erp");
        t.push_row("r0", s0, &["Нұрлан Ахметов", "Астана", "900514300123"]);
        t.push_row("r1", s1, &["Nurlan Akhmetov", "Astana", "900514300123"]);
        t.push_row("r2", s0, &["Нурлан Ахметов", "Астана", ""]);
        t.push_row("r3", s1, &["Алия Серикова", "Алматы", "920310400221"]);
        t.push_row("r4", s0, &["Aliya Serikova", "Almaty", "920310400221"]);
        t
    }

    #[test]
    fn canonical_pass_dedup_emits_each_pair_at_most_once() {
        let t = sample_table();
        let rules = vec![
            BlockingRule::Equi {
                name: "iin".into(),
                fields: vec![BlockingField {
                    column: "iin".into(),
                    normalizer: NormalizeMode::IinBin,
                    prefix_len: None,
                    suffix_len: None,
                    stop_tokens: Vec::new(),
                }],
                max_block_size: 100,
            },
            BlockingRule::Equi {
                name: "phonetic_city".into(),
                fields: vec![
                    BlockingField {
                        column: "name".into(),
                        normalizer: NormalizeMode::Phonetic,
                        prefix_len: Some(6),
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    },
                    BlockingField {
                        column: "city".into(),
                        normalizer: NormalizeMode::KzRuLat,
                        prefix_len: None,
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    },
                ],
                max_block_size: 100,
            },
            BlockingRule::SortedNeighborhood {
                name: "snm_name".into(),
                column: "name".into(),
                normalizer: NormalizeMode::KzRuLat,
                window: 2,
                max_block_size: 100,
                stop_tokens: Vec::new(),
            },
            BlockingRule::MinHashLsh {
                name: "lsh_name".into(),
                column: "name".into(),
                normalizer: NormalizeMode::KzRuLat,
                num_hashes: 32,
                bands: 8,
                shingle_k: 3,
                max_block_size: 100,
                stop_tokens: Vec::new(),
            },
        ];

        let mut seen = HashSet::new();
        let mut dupes = 0usize;
        let stats = generate_candidate_pairs(&t, &rules, &BlockingConfig::default(), |a, b| {
            assert!(a < b);
            if !seen.insert((a, b)) {
                dupes += 1;
            }
        })
        .expect("blocking ok");

        assert_eq!(dupes, 0, "canonical pass dedup must never emit duplicate pairs");
        assert!(seen.contains(&(RecordId(0), RecordId(1))));
        assert!(seen.contains(&(RecordId(0), RecordId(2))));
        assert!(seen.contains(&(RecordId(3), RecordId(4))));
        assert_eq!(stats.total_pairs_emitted, seen.len() as u64);
    }

    #[test]
    fn external_disk_spill_produces_identical_pairs_to_in_memory() {
        let t = sample_table();
        let rules = vec![
            BlockingRule::Equi {
                name: "city".into(),
                fields: vec![BlockingField {
                    column: "city".into(),
                    normalizer: NormalizeMode::KzRuLat,
                    prefix_len: None,
                    suffix_len: None,
                    stop_tokens: Vec::new(),
                }],
                max_block_size: 100,
            },
            BlockingRule::SortedNeighborhood {
                name: "snm_name".into(),
                column: "name".into(),
                normalizer: NormalizeMode::KzRuLat,
                window: 2,
                max_block_size: 100,
                stop_tokens: Vec::new(),
            },
            BlockingRule::MinHashLsh {
                name: "lsh_name".into(),
                column: "name".into(),
                normalizer: NormalizeMode::KzRuLat,
                num_hashes: 32,
                bands: 8,
                shingle_k: 3,
                max_block_size: 100,
                stop_tokens: Vec::new(),
            },
        ];

        let mut mem_pairs = HashSet::new();
        generate_candidate_pairs(&t, &rules, &BlockingConfig::default(), |a, b| {
            mem_pairs.insert((a, b));
        })
        .expect("in-memory blocking");

        let spill_cfg =
            BlockingConfig { force_external_spill: true, memory_budget_bytes: 4096, ..BlockingConfig::default() };
        let mut spill_pairs = HashSet::new();
        let spill_stats = generate_candidate_pairs(&t, &rules, &spill_cfg, |a, b| {
            assert!(spill_pairs.insert((a, b)), "spill emitted duplicate pair ({a}, {b})");
        })
        .expect("spilled blocking");

        assert!(spill_stats.passes[0].spilled_to_disk);
        assert_eq!(mem_pairs, spill_pairs);
    }

    #[test]
    fn skew_guard_skips_oversized_block_without_poisoning_later_pass() {
        let mut t = RecordTable::new(vec!["city".into(), "iin".into()]);
        let s0 = t.intern_source("s0");
        // All 5 share city="Astana" (> max_block_size=3), while r0 and r1 share exact IIN
        t.push_row("r0", s0, &["Astana", "111"]);
        t.push_row("r1", s0, &["Astana", "111"]);
        t.push_row("r2", s0, &["Astana", "222"]);
        t.push_row("r3", s0, &["Astana", "333"]);
        t.push_row("r4", s0, &["Astana", "444"]);

        let rules = vec![
            BlockingRule::Equi {
                name: "city_skew".into(),
                fields: vec![BlockingField {
                    column: "city".into(),
                    normalizer: NormalizeMode::LowerTrim,
                    prefix_len: None,
                    suffix_len: None,
                    stop_tokens: Vec::new(),
                }],
                max_block_size: 3,
            },
            BlockingRule::Equi {
                name: "iin".into(),
                fields: vec![BlockingField {
                    column: "iin".into(),
                    normalizer: NormalizeMode::LowerTrim,
                    prefix_len: None,
                    suffix_len: None,
                    stop_tokens: Vec::new(),
                }],
                max_block_size: 10,
            },
        ];

        let mut pairs = Vec::new();
        let stats = generate_candidate_pairs(&t, &rules, &BlockingConfig::default(), |a, b| {
            pairs.push((a, b));
        })
        .unwrap();

        assert_eq!(stats.passes[0].blocks_skipped_skew, 1);
        assert_eq!(stats.passes[0].pairs_emitted, 0);
        assert_eq!(pairs, vec![(RecordId(0), RecordId(1))]);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn parallel_bucketed_scoring_matches_serial_exactly() {
        let (table, _truth) = crate::pipeline::generate_synthetic_kz_dataset(400, 123);
        let model = ModelSpec::default_person_kz();
        let norm_cols = NormalizedColumns::build(&table, &model);
        let tf_table = TfTable::build(&norm_cols, &model);
        let cfg = BlockingConfig::default();
        #[expect(clippy::cast_possible_truncation, reason = "test review threshold in [0, 1] maps to f32")]
        let review_f32 = model.review_threshold as f32;

        let mut serial_pairs = Vec::new();
        let serial_stats =
            generate_candidate_pairs_with_norm(&table, &model.blocking, &cfg, Some(&norm_cols), |a, b| {
                let sp = crate::scoring::score_pair_fast(&model, &norm_cols, &tf_table, a, b);
                if sp.vetoed || sp.probability >= review_f32 {
                    serial_pairs.push(sp);
                }
            })
            .unwrap();

        let (par_stats, mut par_pairs) =
            score_candidate_pairs_parallel_impl(&table, &model, &norm_cols, &tf_table, &cfg, review_f32, 4);

        assert_eq!(serial_stats.total_pairs_emitted, par_stats.total_pairs_emitted);
        assert_eq!(serial_stats.total_blocks_skipped_skew, par_stats.total_blocks_skipped_skew);
        serial_pairs.sort_by_key(|p| (p.left.0, p.right.0));
        par_pairs.sort_by_key(|p| (p.left.0, p.right.0));
        assert_eq!(serial_pairs, par_pairs, "parallel bucketed scoring must match serial pairs bit-for-bit");

        // Multi-threaded spilled scoring must also match bit-for-bit!
        let spill_cfg = BlockingConfig { force_external_spill: true, memory_budget_bytes: 16 * 1024, ..cfg };
        let (spilled_stats, mut spilled_pairs) =
            score_candidate_pairs_spilled_parallel(&table, &model, &norm_cols, &tf_table, &spill_cfg, 4).unwrap();
        assert_eq!(serial_stats.total_pairs_emitted, spilled_stats.total_pairs_emitted);
        assert!(spilled_stats.passes.iter().all(|p| p.spilled_to_disk));
        spilled_pairs.sort_by_key(|p| (p.left.0, p.right.0));
        assert_eq!(serial_pairs, spilled_pairs, "parallel spilled scoring must match serial bit-for-bit");
    }

    #[test]
    fn stop_tokens_and_skew_warnings_work() {
        let mut t = RecordTable::new(vec!["name".into()]);
        let s0 = t.intern_source("s0");
        for i in 0..25 {
            t.push_row(&format!("r{i}"), s0, &["Acme Holdings LLC"]);
        }
        let rules = vec![BlockingRule::Equi {
            name: "comp".into(),
            fields: vec![BlockingField {
                column: "name".into(),
                normalizer: NormalizeMode::AsciiFold,
                prefix_len: None,
                suffix_len: None,
                stop_tokens: vec!["llc".into(), "holdings".into()],
            }],
            max_block_size: 5,
        }];
        let mut cnt = 0usize;
        let stats = generate_candidate_pairs(&t, &rules, &BlockingConfig::default(), |_, _| cnt += 1).unwrap();
        assert_eq!(cnt, 0);
        assert_eq!(stats.passes[0].records_dropped_skew, 25);
        assert!(!stats.warnings.is_empty(), "dropping >5% of records must emit recall-risk warning");
        assert_eq!(strip_stop_tokens("acme holdings llc", &["llc".into(), "holdings".into()]), "acme");
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn spill_partitions_two_level_fanout_256_and_512() {
        for logical_parts in [256usize, 512usize, 1024usize] {
            let mut spill = SpillPartitions::create(logical_parts, None).expect("create 2-level spill");
            assert_eq!(spill.partition_count(), logical_parts);

            let mut expected: Vec<(u64, u32)> = Vec::with_capacity(5_000);
            for i in 0u32..5_000 {
                // Ensure both distinct hashes and repeated block keys land cleanly in the same fine partition
                let key_id = i / 5;
                let h = fnv1a_64(&key_id.to_le_bytes());
                expected.push((h, i));
                spill.push(h, i).unwrap();
            }
            spill.flush_all().unwrap();

            let mut recovered: Vec<(u64, u32)> = Vec::with_capacity(expected.len());
            let mut seen_keys = crate::hash::FastSet::default();
            for p in 0..spill.partition_count() {
                let mut entries = spill.read_partition(p).unwrap();
                entries.sort_unstable();
                let mut part_keys = crate::hash::FastSet::default();
                for &(h, _) in &entries {
                    part_keys.insert(h);
                }
                for k in part_keys {
                    assert!(seen_keys.insert(k), "key hash {k} split across two fine partitions!");
                }
                recovered.extend(entries);
            }
            expected.sort_unstable();
            recovered.sort_unstable();
            assert_eq!(recovered, expected);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn multi_round_snm_merge_preserves_all_entries_without_overwriting_inputs() {
        let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rmatch_snm_multiround_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let _cleanup = TempCleanupDir(dir.clone());

        // Create 30 sorted run files and merge with max_fanin=4 -> forces 3 merge rounds (30 -> 8 -> 2)!
        let mut expected: Vec<(String, u32)> = Vec::new();
        let mut run_paths: Vec<PathBuf> = Vec::new();
        let mut rid = 0u32;
        for run_idx in 0..30usize {
            let mut entries: Vec<(String, u32)> = Vec::new();
            for j in 0..15usize {
                let key = format!("k_{:03}_{:02}", (run_idx * 7 + j * 13) % 97, j);
                entries.push((key.clone(), rid));
                expected.push((key, rid));
                rid += 1;
            }
            entries.sort_unstable();
            let rp = dir.join(format!("run_{run_idx:05}.bin"));
            let mut w = BufWriter::new(File::create(&rp).unwrap());
            for (k, id) in &entries {
                let kb = k.as_bytes();
                w.write_all(&u32::try_from(kb.len()).unwrap().to_le_bytes()).unwrap();
                w.write_all(kb).unwrap();
                w.write_all(&id.to_le_bytes()).unwrap();
            }
            w.flush().unwrap();
            run_paths.push(rp);
        }

        let reduced = reduce_snm_runs(&dir, run_paths, 4).expect("multi-round merge");
        assert!(reduced.len() <= 4 && !reduced.is_empty());

        let final_out = dir.join("final.bin");
        merge_snm_run_files(&reduced, &final_out).expect("final merge");
        let mut rd = BufReader::new(File::open(&final_out).unwrap());
        let mut got = Vec::new();
        while let Some(entry) = read_snm_entry(&mut rd).unwrap() {
            got.push(entry);
        }
        expected.sort_unstable();
        assert_eq!(got, expected, "multi-round SNM merge must preserve 100% of sorted entries");
    }
}
