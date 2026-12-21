//! Fellegi-Sunter probabilistic scoring, Term Frequency (TF) adjustment, Multi-Pass EM training,
//! `cannot-link` hard vetoes, and structured Waterfall explainability.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io;

use serde::{Deserialize, Serialize};

use crate::blocking::BlockingConfig;
use crate::hash::{FastMap, fnv1a_64, splitmix64};
use crate::model::{ComparatorKind, ComparisonLevel, ComparisonRule, LinkMode, ModelSpec};
use crate::normalize::normalize_value_cow;
use crate::similarity::{
    alias_best_match, cosine_trigrams, damerau_levenshtein_sim, date_abs_diff_days, geo_haversine_km, jaccard_tokens,
    jaro, jaro_winkler, monge_elkan, numeric_abs_diff, relative_numeric_diff,
};
use crate::storage::{RecordId, RecordTable, StringColumn};

/// Backing lookup for a comparison's optional `swap_column`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapColRef {
    None,
    /// Reuses an already-normalized comparison column `cols[idx]`.
    Comp(usize),
    /// Uses an extra normalized column `extra_swap_cols[idx]`.
    Extra(usize),
}

/// Pre-normalized comparison columns cached once per pipeline run to avoid repeated normalization in hot pair loops.
#[derive(Debug, Clone)]
pub struct NormalizedColumns {
    pub cols: Vec<StringColumn>,
    /// `(column_name, normalizer)` pairs parallel to `cols` so blocking rules can reuse already-normalized columns in O(1).
    pub specs: Vec<(String, crate::normalize::NormalizeMode)>,
    /// 1-bit validity bitsets (`u64` words) for validated ID comparisons (`IinBin`, `RuInn`, `RuOgrn`,
    /// `UaEdrpou`, `UaRnokpp`, `EuVat`, `Lei`, `Iban`, `Bic`; empty for other comparators).
    pub valid_iin_bits: Vec<Vec<u64>>,
    /// Optional L2-normalized dense vector columns parallel to `model.comparisons` (populated for `CosineVector`).
    pub vector_cols: Vec<Option<crate::vector::VectorColumn>>,
    /// Per-comparison reference to normalized `swap_column` (if configured).
    pub swap_refs: Vec<SwapColRef>,
    /// Additional normalized columns needed solely for `swap_column` references not matching an existing `(column, normalizer)`.
    pub extra_swap_cols: Vec<StringColumn>,
}

#[inline]
fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn get_bit(bits: &[u64], idx: usize) -> bool {
    let word = idx >> 6;
    word < bits.len() && (bits[word] & (1u64 << (idx & 63))) != 0
}

fn build_valid_id_bitset(col: &StringColumn, kind: crate::validators::ValidatedIdKind) -> Vec<u64> {
    let n = col.len();
    let mut bits = vec![0u64; n.div_ceil(64)];
    for r in 0..n {
        let v = col.get(r);
        if !v.is_empty() && crate::validators::validate_id(kind, v) {
            set_bit(&mut bits, r);
        }
    }
    bits
}

fn build_vector_col_from_table(table: &RecordTable, col_name: &str) -> crate::vector::VectorColumn {
    if let Some(existing) = table.vector_column(col_name)
        && existing.len() == table.len()
    {
        return existing.clone();
    }
    let mut vcol = crate::vector::VectorColumn::default();
    let Some(ci) = table.column_index(col_name) else {
        for _ in 0..table.len() {
            vcol.push_str("");
        }
        return vcol;
    };
    #[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
    for r in 0..table.len() {
        let raw = table.get(RecordId(r as u32), ci);
        vcol.push_str(raw);
    }
    vcol
}

#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
fn build_single_norm_col(
    table: &RecordTable,
    col_name: &str,
    norm_mode: crate::normalize::NormalizeMode,
) -> StringColumn {
    let n = table.len();
    let Some(ci) = table.column_index(col_name) else {
        let mut col = StringColumn::with_capacity(n, 0);
        for _ in 0..n {
            col.push_empty();
        }
        return col;
    };

    #[cfg(not(target_family = "wasm"))]
    if n >= 8_192 {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(16);
        if threads > 1 {
            let chunk = n.div_ceil(threads).max(1);
            let parts: Vec<StringColumn> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(threads);
                for t in 0..threads {
                    let start = t * chunk;
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk).min(n);
                    handles.push(s.spawn(move || {
                        let mut col = StringColumn::with_capacity(end - start, 12);
                        for r in start..end {
                            let raw = table.get(RecordId(r as u32), ci);
                            let norm = normalize_value_cow(raw, norm_mode);
                            col.push_raw(&norm);
                        }
                        col
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| match h.join() {
                        Ok(col) => col,
                        Err(payload) => std::panic::resume_unwind(payload),
                    })
                    .collect()
            });
            return StringColumn::concat(parts);
        }
    }

    let mut col = StringColumn::with_capacity(n, 12);
    for r in 0..n {
        let raw = table.get(RecordId(r as u32), ci);
        let norm = normalize_value_cow(raw, norm_mode);
        col.push_raw(&norm);
    }
    col
}

impl NormalizedColumns {
    /// Normalize all columns referenced by `model.comparisons` (parallelized across CPU cores on native targets).
    #[must_use]
    pub fn build(table: &RecordTable, model: &ModelSpec) -> Self {
        let specs: Vec<(String, crate::normalize::NormalizeMode)> =
            model.comparisons.iter().map(|r| (r.column.clone(), r.normalizer)).collect();
        let mut cols = Vec::with_capacity(model.comparisons.len());
        let mut valid_iin_bits = Vec::with_capacity(model.comparisons.len());
        let mut vector_cols = Vec::with_capacity(model.comparisons.len());

        for rule in &model.comparisons {
            let col = build_single_norm_col(table, &rule.column, rule.normalizer);
            if let Some(kind) = rule.comparator.validated_id_kind() {
                valid_iin_bits.push(build_valid_id_bitset(&col, kind));
            } else {
                valid_iin_bits.push(Vec::new());
            }
            if rule.comparator == ComparatorKind::CosineVector {
                vector_cols.push(Some(build_vector_col_from_table(table, &rule.column)));
            } else {
                vector_cols.push(None);
            }
            cols.push(col);
        }

        let mut swap_refs = Vec::with_capacity(model.comparisons.len());
        let mut extra_swap_cols: Vec<StringColumn> = Vec::new();
        let mut extra_swap_specs: Vec<(String, crate::normalize::NormalizeMode)> = Vec::new();
        for rule in &model.comparisons {
            let Some(ref swap_col) = rule.swap_column else {
                swap_refs.push(SwapColRef::None);
                continue;
            };
            if let Some(pos) = specs.iter().position(|(c, nm)| c == swap_col && *nm == rule.normalizer) {
                swap_refs.push(SwapColRef::Comp(pos));
            } else if let Some(pos) =
                extra_swap_specs.iter().position(|(c, nm)| c == swap_col && *nm == rule.normalizer)
            {
                swap_refs.push(SwapColRef::Extra(pos));
            } else {
                let pos = extra_swap_cols.len();
                extra_swap_cols.push(build_single_norm_col(table, swap_col, rule.normalizer));
                extra_swap_specs.push((swap_col.clone(), rule.normalizer));
                swap_refs.push(SwapColRef::Extra(pos));
            }
        }

        Self { cols, specs, valid_iin_bits, vector_cols, swap_refs, extra_swap_cols }
    }

    /// Return the pre-normalized dense [`crate::vector::VectorColumn`] for a `CosineVector` comparison, if any.
    #[must_use]
    #[inline]
    pub fn vector_col(&self, comp_idx: usize) -> Option<&crate::vector::VectorColumn> {
        self.vector_cols.get(comp_idx)?.as_ref()
    }

    /// Evaluate dense cosine similarity between two rows for a `CosineVector` comparison.
    #[must_use]
    #[inline]
    pub fn cosine_pair(&self, comp_idx: usize, left: RecordId, right: RecordId) -> Option<f64> {
        self.vector_col(comp_idx)?.cosine_rows(left.as_usize(), right.as_usize()).map(f64::from)
    }

    #[must_use]
    #[inline]
    pub fn get(&self, comp_idx: usize, rec: RecordId) -> &str {
        self.cols[comp_idx].get(rec.as_usize())
    }

    /// Return the precomputed 1-bit valid IIN/BIN flag for `rec` (`Some(bool)` when `comp_idx` is an `IinBin` comparison).
    #[must_use]
    #[inline]
    pub fn is_valid_iin(&self, comp_idx: usize, rec: RecordId) -> Option<bool> {
        let bits = self.valid_iin_bits.get(comp_idx)?;
        if bits.is_empty() {
            return None;
        }
        Some(get_bit(bits, rec.as_usize()))
    }

    /// Return the pre-normalized partner `swap_column` value for `rec`, if configured on `comp_idx`.
    #[must_use]
    #[inline]
    pub fn get_swap(&self, comp_idx: usize, rec: RecordId) -> Option<&str> {
        match self.swap_refs.get(comp_idx).copied().unwrap_or(SwapColRef::None) {
            SwapColRef::None => None,
            SwapColRef::Comp(idx) => Some(self.cols[idx].get(rec.as_usize())),
            SwapColRef::Extra(idx) => Some(self.extra_swap_cols[idx].get(rec.as_usize())),
        }
    }

    /// Find an already-normalized column matching `(column, normalizer)` so blocking skips redundant normalization.
    #[must_use]
    pub fn find_column(&self, column: &str, normalizer: crate::normalize::NormalizeMode) -> Option<&StringColumn> {
        self.specs.iter().position(|(c, nm)| c == column && *nm == normalizer).map(|idx| &self.cols[idx])
    }
}

/// Zero-copy or hash-map reference to a single column's Term Frequency (TF) dictionary.
#[derive(Debug, Clone, Copy)]
pub enum TfColRef<'a> {
    Map(&'a ColumnTf),
    Pod { total_non_null: u64, hashes: &'a [u64], counts: &'a [u32] },
}

impl TfColRef<'_> {
    #[must_use]
    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "term frequency ratio intentionally divides by total_non_null as f64"
    )]
    pub fn frequency(&self, normalized_value: &str) -> Option<f64> {
        if normalized_value.is_empty() {
            return None;
        }
        match *self {
            Self::Map(col) => col.frequency(normalized_value),
            Self::Pod { total_non_null, hashes, counts } => {
                if total_non_null < MIN_TF_POPULATION {
                    return None;
                }
                let h = fnv1a_64(normalized_value.as_bytes());
                let cnt = hashes.binary_search(&h).map_or(1, |pos| counts[pos].max(1));
                Some((f64::from(cnt) / total_non_null as f64).clamp(1e-9, 1.0))
            }
        }
    }
}

/// Per-column Term Frequency (TF) table storing `(fnv1a_64(norm_val) -> count)` and `total_non_null`.
#[derive(Debug, Clone, Default)]
pub struct TfTable {
    /// Parallel to `model.comparisons`. Empty map when TF adjustment is unused for that comparison.
    pub per_comparison: Vec<ColumnTf>,
}

/// Frequency counts for a single normalized comparison column.
#[derive(Debug, Clone, Default)]
pub struct ColumnTf {
    pub total_non_null: u64,
    pub counts: FastMap<u64, u32>,
}

/// Minimum non-null population before empirical Term Frequency (TF) adjustment activates.
/// Below this size, a single duplicate pair has `tf = 2 / N`, which would self-penalize true matches.
pub const MIN_TF_POPULATION: u64 = 50;

impl ColumnTf {
    #[must_use]
    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "term frequency ratio intentionally divides by total_non_null as f64"
    )]
    pub fn frequency(&self, normalized_value: &str) -> Option<f64> {
        if self.total_non_null < MIN_TF_POPULATION || normalized_value.is_empty() {
            return None;
        }
        let h = fnv1a_64(normalized_value.as_bytes());
        let cnt = self.counts.get(&h).copied().unwrap_or(1).max(1);
        Some((f64::from(cnt) / self.total_non_null as f64).clamp(1e-9, 1.0))
    }
}

impl TfTable {
    /// Compute TF dictionaries for all comparisons that have at least one `tf_adjustment = true` level.
    #[must_use]
    pub fn build(norm_cols: &NormalizedColumns, model: &ModelSpec) -> Self {
        #[cfg(not(target_family = "wasm"))]
        {
            let tf_count = model.comparisons.iter().filter(|r| r.levels.iter().any(|l| l.tf_adjustment)).count();
            if tf_count > 1 && norm_cols.cols.first().is_some_and(|c| c.len() >= 8_192) {
                let per_comparison: Vec<ColumnTf> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(model.comparisons.len());
                    for (idx, rule) in model.comparisons.iter().enumerate() {
                        let needs_tf = rule.levels.iter().any(|l| l.tf_adjustment);
                        let col = &norm_cols.cols[idx];
                        handles.push(s.spawn(move || {
                            if !needs_tf {
                                return ColumnTf::default();
                            }
                            build_column_tf(col)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| match h.join() {
                            Ok(col) => col,
                            Err(payload) => std::panic::resume_unwind(payload),
                        })
                        .collect()
                });
                return Self { per_comparison };
            }
        }

        let mut per_comparison = Vec::with_capacity(model.comparisons.len());
        for (idx, rule) in model.comparisons.iter().enumerate() {
            let needs_tf = rule.levels.iter().any(|l| l.tf_adjustment);
            if !needs_tf {
                per_comparison.push(ColumnTf::default());
                continue;
            }
            per_comparison.push(build_column_tf(&norm_cols.cols[idx]));
        }
        Self { per_comparison }
    }

    /// Encode into compact binary payload for `RMATCH01`'s `TfDictSection`.
    ///
    /// Prunes singletons (`count <= 1`) because unseen keys default to count `1` on lookup,
    /// reducing `TfDictSection` size by 80–95% on high-cardinality columns.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "TfDictSection header stores comparison and entry counts as u32"
    )]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&1u32.to_le_bytes()); // version
        out.extend_from_slice(&(self.per_comparison.len() as u32).to_le_bytes());
        for col in &self.per_comparison {
            out.extend_from_slice(&col.total_non_null.to_le_bytes());
            let mut entries: Vec<(u64, u32)> =
                col.counts.iter().filter(|&(_, &c)| c > 1).map(|(&h, &c)| (h, c)).collect();
            entries.sort_unstable();
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for (h, c) in entries {
                out.extend_from_slice(&h.to_le_bytes());
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        out
    }

    /// Decode from `RMATCH01`'s `TfDictSection`.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidData`] if the binary header or payload is truncated,
    /// has an unsupported version, or declares counts that exceed the payload length.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let bad = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, format!("TfDictSection: {msg}"));
        let (ver_bytes, rest) = bytes.split_first_chunk::<4>().ok_or_else(|| bad("truncated header"))?;
        let ver = u32::from_le_bytes(*ver_bytes);
        if ver != 1 {
            return Err(bad("unsupported version"));
        }
        let (n_cols_bytes, mut cursor) = rest.split_first_chunk::<4>().ok_or_else(|| bad("truncated header"))?;
        let n_cols =
            usize::try_from(u32::from_le_bytes(*n_cols_bytes)).map_err(|_| bad("column count exceeds memory"))?;
        if n_cols > cursor.len() / 12 {
            return Err(bad("column count exceeds payload size"));
        }
        let mut per_comparison = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            let (total_bytes, after_total) =
                cursor.split_first_chunk::<8>().ok_or_else(|| bad("truncated column header"))?;
            let (entry_bytes, after_hdr) =
                after_total.split_first_chunk::<4>().ok_or_else(|| bad("truncated column header"))?;
            let total_non_null = u64::from_le_bytes(*total_bytes);
            let entry_count = usize::try_from(u32::from_le_bytes(*entry_bytes))
                .map_err(|_| bad("entry count exceeds addressable memory"))?;
            let needed = entry_count.checked_mul(12).ok_or_else(|| bad("entry count overflow"))?;
            let (entries_slice, next_cursor) =
                after_hdr.split_at_checked(needed).ok_or_else(|| bad("truncated entries"))?;
            let mut counts: FastMap<u64, u32> =
                FastMap::with_capacity_and_hasher(entry_count, crate::hash::FastHasher::default());
            let mut entry_cursor = entries_slice;
            while let Some((pair_bytes, tail)) = entry_cursor.split_first_chunk::<12>() {
                let h = u64::from_le_bytes([
                    pair_bytes[0],
                    pair_bytes[1],
                    pair_bytes[2],
                    pair_bytes[3],
                    pair_bytes[4],
                    pair_bytes[5],
                    pair_bytes[6],
                    pair_bytes[7],
                ]);
                let c = u32::from_le_bytes([pair_bytes[8], pair_bytes[9], pair_bytes[10], pair_bytes[11]]);
                counts.insert(h, c);
                entry_cursor = tail;
            }
            cursor = next_cursor;
            per_comparison.push(ColumnTf { total_non_null, counts });
        }
        Ok(Self { per_comparison })
    }
}

/// Classification outcome for a scored pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchDecision {
    Match,
    PossibleMatch,
    NonMatch,
    Vetoed,
}

/// Compact scored pair stored during batch deduplication/linkage (20 bytes/pair).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScoredPair {
    pub left: RecordId,
    pub right: RecordId,
    pub weight: f32,
    pub probability: f32,
    pub vetoed: bool,
}

/// One step in a Fellegi-Sunter Waterfall explanation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterfallStep {
    pub comparison: String,
    pub column: String,
    pub left_value: String,
    pub right_value: String,
    pub level_label: String,
    pub similarity: Option<f64>,
    pub is_null: bool,
    pub m: f64,
    pub u: f64,
    pub tf_value: Option<f64>,
    pub tf_adjustment_log2: f64,
    pub bayes_factor_log2: f64,
    pub cumulative_log2_odds: f64,
    pub vetoed: bool,
}

/// Full per-field Waterfall explanation for why two records matched, stayed borderline, or were vetoed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchExplanation {
    pub left_id: String,
    pub right_id: String,
    pub prior_lambda: f64,
    pub prior_log2_odds: f64,
    pub steps: Vec<WaterfallStep>,
    pub match_weight: f64,
    pub match_probability: f64,
    pub decision: MatchDecision,
    pub veto_reason: Option<String>,
}

impl MatchExplanation {
    /// Serialize this Waterfall explanation to pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidData`] if JSON serialization fails.
    pub fn to_json_pretty(&self) -> io::Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

/// Outcome of evaluating a single comparison rule on two normalized values.
#[derive(Debug, Clone, Copy)]
pub struct LevelEval {
    /// Index into `rule.levels`, or `None` if null/unparseable (neutral BF = 1.0).
    pub level_idx: Option<usize>,
    /// Numeric similarity `[0, 1]` or distance `>= 0`.
    pub metric: Option<f64>,
    /// Hard `cannot-link` veto triggered.
    pub vetoed: bool,
    /// Optional human-readable veto reason tag.
    pub veto_tag: Option<&'static str>,
}

/// Evaluate one [`ComparisonRule`] on two already-normalized values.
#[must_use]
pub fn evaluate_comparison(rule: &ComparisonRule, a: &str, b: &str) -> LevelEval {
    if a.is_empty() || b.is_empty() {
        return LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None };
    }

    if let Some(kind) = rule.comparator.validated_id_kind() {
        return eval_validated_id(kind, rule, a, b);
    }

    match rule.comparator {
        ComparatorKind::IinBin
        | ComparatorKind::RuInn
        | ComparatorKind::RuOgrn
        | ComparatorKind::UaEdrpou
        | ComparatorKind::UaRnokpp
        | ComparatorKind::EuVat
        | ComparatorKind::Lei
        | ComparatorKind::Iban
        | ComparatorKind::Bic => unreachable!("handled above by validated_id_kind()"),
        ComparatorKind::CosineVector => eval_cosine_vector_str(rule, a, b),
        ComparatorKind::Exact => {
            if a == b {
                pick_sim_level(&rule.levels, 1.0)
            } else if rule.cannot_link_on_mismatch {
                LevelEval {
                    level_idx: Some(rule.levels.len() - 1),
                    metric: Some(0.0),
                    vetoed: true,
                    veto_tag: Some("exact_cannot_link_mismatch"),
                }
            } else {
                pick_sim_level(&rule.levels, 0.0)
            }
        }
        ComparatorKind::Jaro => pick_sim_level(&rule.levels, jaro(a, b)),
        ComparatorKind::JaroWinkler => pick_sim_level(&rule.levels, jaro_winkler(a, b)),
        ComparatorKind::DamerauLevenshtein => pick_sim_level(&rule.levels, damerau_levenshtein_sim(a, b)),
        ComparatorKind::JaccardTokens => pick_sim_level(&rule.levels, jaccard_tokens(a, b)),
        ComparatorKind::CosineTrigram => pick_sim_level(&rule.levels, cosine_trigrams(a, b)),
        ComparatorKind::NumericTolerance => match numeric_abs_diff(a, b) {
            Some(d) => pick_dist_level(&rule.levels, d),
            None => LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
        },
        ComparatorKind::RelativeNumericTolerance => match relative_numeric_diff(a, b) {
            Some(d) => pick_dist_level(&rule.levels, d),
            None => LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
        },
        ComparatorKind::DateToleranceDays => match date_abs_diff_days(a, b) {
            Some(d) => pick_dist_level(&rule.levels, f64::from(d)),
            None => LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
        },
        ComparatorKind::GeoHaversineKm => match geo_haversine_km(a, b) {
            Some(d) => pick_dist_level(&rule.levels, d),
            None => LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
        },
        ComparatorKind::MongeElkan => pick_sim_level(&rule.levels, monge_elkan(a, b)),
        ComparatorKind::AliasBestMatch => {
            let sep = rule.alias_separator.as_deref().unwrap_or("|");
            pick_sim_level(&rule.levels, alias_best_match(a, b, sep))
        }
    }
}

/// Evaluate a [`ComparisonRule`] with optional precomputed IIN validity flags and optional partner
/// `swap_column` values (`first_name <-> surname`).
#[must_use]
#[inline]
pub fn evaluate_comparison_ext(
    rule: &ComparisonRule,
    a: &str,
    b: &str,
    valid_iin_a: Option<bool>,
    valid_iin_b: Option<bool>,
    swap_a: Option<&str>,
    swap_b: Option<&str>,
) -> LevelEval {
    if let Some(kind) = rule.comparator.validated_id_kind()
        && let (Some(va), Some(vb)) = (valid_iin_a, valid_iin_b)
    {
        if !va || !vb {
            return LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None };
        }
        let same = if kind == crate::validators::ValidatedIdKind::KzIinBin
            && a.len() == 12
            && b.len() == 12
            && a.bytes().all(|x| x.is_ascii_digit())
            && b.bytes().all(|x| x.is_ascii_digit())
        {
            a == b
        } else {
            match (
                crate::validators::normalize_and_validate_id(kind, a),
                crate::validators::normalize_and_validate_id(kind, b),
            ) {
                (Some(ca), Some(cb)) => ca == cb,
                _ => return LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
            }
        };
        if same {
            return pick_sim_level(&rule.levels, 1.0);
        }
        if rule.cannot_link_on_mismatch {
            let tag = if kind == crate::validators::ValidatedIdKind::KzIinBin {
                "conflicting_valid_iin_bin"
            } else {
                "conflicting_valid_id"
            };
            return LevelEval {
                level_idx: Some(rule.levels.len() - 1),
                metric: Some(0.0),
                vetoed: true,
                veto_tag: Some(tag),
            };
        }
        return pick_sim_level(&rule.levels, 0.0);
    }

    if let (Some(sa), Some(sb)) = (swap_a, swap_b)
        && !rule.comparator.is_distance()
        && rule.comparator.validated_id_kind().is_none()
        && rule.comparator != ComparatorKind::CosineVector
    {
        let direct_sim =
            if !a.is_empty() && !b.is_empty() { Some(compute_similarity_metric(rule, a, b)) } else { None };
        let swap_sim = if !a.is_empty() && !sb.is_empty() && !sa.is_empty() && !b.is_empty() {
            let s1 = compute_similarity_metric(rule, a, sb);
            let s2 = compute_similarity_metric(rule, sa, b);
            Some(s1.min(s2))
        } else {
            None
        };
        return match (direct_sim, swap_sim) {
            (Some(d), Some(sw)) => {
                let best = d.max(sw);
                if rule.comparator == ComparatorKind::Exact && best < 1.0 && rule.cannot_link_on_mismatch {
                    LevelEval {
                        level_idx: Some(rule.levels.len() - 1),
                        metric: Some(0.0),
                        vetoed: true,
                        veto_tag: Some("exact_cannot_link_mismatch"),
                    }
                } else {
                    pick_sim_level(&rule.levels, best)
                }
            }
            (Some(d), None) => {
                if rule.comparator == ComparatorKind::Exact && d < 1.0 && rule.cannot_link_on_mismatch {
                    LevelEval {
                        level_idx: Some(rule.levels.len() - 1),
                        metric: Some(0.0),
                        vetoed: true,
                        veto_tag: Some("exact_cannot_link_mismatch"),
                    }
                } else {
                    pick_sim_level(&rule.levels, d)
                }
            }
            (None, Some(sw)) => pick_sim_level(&rule.levels, sw),
            (None, None) => LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
        };
    }

    evaluate_comparison(rule, a, b)
}

#[inline]
fn compute_similarity_metric(rule: &ComparisonRule, a: &str, b: &str) -> f64 {
    match rule.comparator {
        ComparatorKind::Exact => {
            if a == b {
                1.0
            } else {
                0.0
            }
        }
        ComparatorKind::Jaro => jaro(a, b),
        ComparatorKind::JaroWinkler => jaro_winkler(a, b),
        ComparatorKind::DamerauLevenshtein => damerau_levenshtein_sim(a, b),
        ComparatorKind::JaccardTokens => jaccard_tokens(a, b),
        ComparatorKind::CosineTrigram => cosine_trigrams(a, b),
        ComparatorKind::MongeElkan => monge_elkan(a, b),
        ComparatorKind::AliasBestMatch => alias_best_match(a, b, rule.alias_separator.as_deref().unwrap_or("|")),
        ComparatorKind::NumericTolerance
        | ComparatorKind::RelativeNumericTolerance
        | ComparatorKind::DateToleranceDays
        | ComparatorKind::GeoHaversineKm
        | ComparatorKind::IinBin
        | ComparatorKind::RuInn
        | ComparatorKind::RuOgrn
        | ComparatorKind::UaEdrpou
        | ComparatorKind::UaRnokpp
        | ComparatorKind::EuVat
        | ComparatorKind::Lei
        | ComparatorKind::Iban
        | ComparatorKind::Bic
        | ComparatorKind::CosineVector => 0.0,
    }
}

fn eval_validated_id(kind: crate::validators::ValidatedIdKind, rule: &ComparisonRule, a: &str, b: &str) -> LevelEval {
    if let (Some(ca), Some(cb)) =
        (crate::validators::normalize_and_validate_id(kind, a), crate::validators::normalize_and_validate_id(kind, b))
    {
        if ca == cb {
            return pick_sim_level(&rule.levels, 1.0);
        }
        if rule.cannot_link_on_mismatch {
            let tag = if kind == crate::validators::ValidatedIdKind::KzIinBin {
                "conflicting_valid_iin_bin"
            } else {
                "conflicting_valid_id"
            };
            return LevelEval {
                level_idx: Some(rule.levels.len() - 1),
                metric: Some(0.0),
                vetoed: true,
                veto_tag: Some(tag),
            };
        }
        return pick_sim_level(&rule.levels, 0.0);
    }
    LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None }
}

fn eval_cosine_vector_str(rule: &ComparisonRule, a: &str, b: &str) -> LevelEval {
    let Some(va) = crate::vector::parse_vector_str(a, None) else {
        return LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None };
    };
    let Some(vb) = crate::vector::parse_vector_str(b, Some(va.len())) else {
        return LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None };
    };
    let mut ua = vec![0.0_f32; va.len()];
    let mut ub = vec![0.0_f32; vb.len()];
    if !crate::vector::normalize_unit_f32(&va, &mut ua) || !crate::vector::normalize_unit_f32(&vb, &mut ub) {
        return LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None };
    }
    match crate::vector::cosine_unit_f32(&ua, &ub) {
        Some(sim) => pick_sim_level(&rule.levels, f64::from(sim)),
        None => LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
    }
}

/// Evaluate a precomputed cosine similarity score against a `CosineVector` rule's levels.
#[must_use]
#[inline]
pub fn evaluate_cosine_similarity(rule: &ComparisonRule, sim: Option<f64>) -> LevelEval {
    match sim {
        Some(s) if s.is_finite() => pick_sim_level(&rule.levels, s.clamp(-1.0, 1.0)),
        _ => LevelEval { level_idx: None, metric: None, vetoed: false, veto_tag: None },
    }
}

#[inline]
fn pick_sim_level(levels: &[ComparisonLevel], sim: f64) -> LevelEval {
    for (idx, lv) in levels.iter().enumerate() {
        let matched = lv.threshold.is_none_or(|t| sim >= t);
        if matched {
            return LevelEval {
                level_idx: Some(idx),
                metric: Some(sim),
                vetoed: lv.cannot_link,
                veto_tag: if lv.cannot_link { Some("level_cannot_link") } else { None },
            };
        }
    }
    let last = levels.len() - 1;
    LevelEval {
        level_idx: Some(last),
        metric: Some(sim),
        vetoed: levels[last].cannot_link,
        veto_tag: if levels[last].cannot_link { Some("level_cannot_link") } else { None },
    }
}

#[inline]
fn pick_dist_level(levels: &[ComparisonLevel], dist: f64) -> LevelEval {
    for (idx, lv) in levels.iter().enumerate() {
        let matched = lv.threshold.is_none_or(|t| dist <= t);
        if matched {
            return LevelEval {
                level_idx: Some(idx),
                metric: Some(dist),
                vetoed: lv.cannot_link,
                veto_tag: if lv.cannot_link { Some("level_cannot_link") } else { None },
            };
        }
    }
    let last = levels.len() - 1;
    LevelEval {
        level_idx: Some(last),
        metric: Some(dist),
        vetoed: levels[last].cannot_link,
        veto_tag: if levels[last].cannot_link { Some("level_cannot_link") } else { None },
    }
}

/// Convert prior probability `lambda` in `(0, 1)` to log2 odds.
#[must_use]
#[inline]
pub fn prob_to_log2_odds(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    (p / (1.0 - p)).log2()
}

/// Convert log2 odds back to posterior probability in `(0, 1)`.
#[must_use]
#[inline]
pub fn log2_odds_to_prob(log2_odds: f64) -> f64 {
    if log2_odds >= 40.0 {
        return 1.0 - 1e-12;
    }
    if log2_odds <= -40.0 {
        return 1e-12;
    }
    1.0 / (1.0 + 2.0_f64.powf(-log2_odds))
}

/// Maximum absolute TF log2 adjustment (`compute_tf_adjustment_log2_ref` clamps to `[-12.0, +12.0]`).
pub const MAX_TF_ADJUSTMENT_LOG2: f64 = 12.0;

#[inline]
pub(crate) fn compute_tf_adjustment_log2_ref(
    level: &ComparisonLevel,
    tf_col: Option<TfColRef<'_>>,
    val_a: &str,
    val_b: &str,
) -> (Option<f64>, f64) {
    if !level.tf_adjustment || level.tf_weight == 0.0 {
        return (None, 0.0);
    }
    let Some(col) = tf_col else {
        return (None, 0.0);
    };
    let fa = col.frequency(val_a);
    let fb = col.frequency(val_b);
    let tf = match (fa, fb) {
        (Some(x), Some(y)) => x.max(y),
        (Some(x), None) | (None, Some(x)) => x,
        (None, None) => return (None, 0.0),
    };
    let u = level.u.clamp(1e-9, 1.0 - 1e-9);
    let adj = (level.tf_weight * (u / tf).log2()).clamp(-MAX_TF_ADJUSTMENT_LOG2, MAX_TF_ADJUSTMENT_LOG2);
    (Some(tf), adj)
}

#[inline]
pub(crate) fn compute_tf_adjustment_log2(
    level: &ComparisonLevel,
    tf_col: Option<&ColumnTf>,
    val_a: &str,
    val_b: &str,
) -> (Option<f64>, f64) {
    compute_tf_adjustment_log2_ref(level, tf_col.map(TfColRef::Map), val_a, val_b)
}

/// Precompiled Fellegi-Sunter hot-loop scorer avoiding repeated `log2()` and `powf()` calls per pair,
/// with exact TF-safe upper-bound suffix pruning (`suffix_max_weight`).
#[derive(Debug, Clone)]
pub struct CompiledScorer {
    pub prior_log2_odds: f64,
    pub review_log2_odds: f64,
    /// Precomputed `log2(m / u)` per `(comparison_idx, level_idx)`.
    pub base_bf: Vec<Vec<f64>>,
    /// Whether each comparison has any level with `tf_adjustment = true`.
    pub has_tf: Vec<bool>,
    /// TF-safe upper bound on total remaining log2-odds gain from comparisons `idx..n_comp`
    /// (length `n_comp + 1`, `suffix_max_weight[n_comp] == 0.0`).
    /// Includes `+MAX_TF_ADJUSTMENT_LOG2` (`+12.0`) for any level with active TF adjustment so rare
    /// high-TF-boost matches are never prematurely pruned.
    pub suffix_max_weight: Vec<f64>,
    /// Whether any comparison in `idx..n_comp` can emit a hard `cannot-link` veto
    /// (length `n_comp + 1`). Pruning never skips remaining comparisons while `suffix_has_veto[idx]` is `true`.
    pub suffix_has_veto: Vec<bool>,
}

impl CompiledScorer {
    /// Compile a [`ModelSpec`] into precomputed log2-odds tables and TF-safe suffix bounds.
    #[must_use]
    pub fn compile(model: &ModelSpec) -> Self {
        let n_comp = model.comparisons.len();
        let prior_log2_odds = prob_to_log2_odds(model.prior_lambda);
        let review_log2_odds =
            if model.review_threshold <= 0.0 { f64::NEG_INFINITY } else { prob_to_log2_odds(model.review_threshold) };
        let mut base_bf = Vec::with_capacity(n_comp);
        let mut has_tf = Vec::with_capacity(n_comp);
        let mut max_gain = Vec::with_capacity(n_comp);
        let mut can_veto = Vec::with_capacity(n_comp);
        for rule in &model.comparisons {
            let mut bfs = Vec::with_capacity(rule.levels.len());
            let mut any_tf = false;
            // Null/missing comparison contributes `0.0`, so the per-rule upper bound is always `>= 0.0`.
            let mut best_rule_gain = 0.0f64;
            let mut rule_veto = rule.cannot_link_on_mismatch;
            for lv in &rule.levels {
                let m = lv.m.clamp(1e-9, 1.0 - 1e-9);
                let u = lv.u.clamp(1e-9, 1.0 - 1e-9);
                let bf = (m / u).log2();
                bfs.push(bf);
                let tf_cap = if lv.tf_adjustment && lv.tf_weight != 0.0 {
                    any_tf = true;
                    MAX_TF_ADJUSTMENT_LOG2
                } else {
                    0.0
                };
                if lv.cannot_link {
                    rule_veto = true;
                } else {
                    best_rule_gain = best_rule_gain.max(bf + tf_cap);
                }
            }
            base_bf.push(bfs);
            has_tf.push(any_tf);
            max_gain.push(best_rule_gain);
            can_veto.push(rule_veto);
        }

        let mut suffix_max_weight = vec![0.0f64; n_comp + 1];
        let mut suffix_has_veto = vec![false; n_comp + 1];
        for i in (0..n_comp).rev() {
            suffix_max_weight[i] = suffix_max_weight[i + 1] + max_gain[i];
            suffix_has_veto[i] = suffix_has_veto[i + 1] || can_veto[i];
        }

        Self { prior_log2_odds, review_log2_odds, base_bf, has_tf, suffix_max_weight, suffix_has_veto }
    }

    /// Score a pair in the hot loop with TF-safe early-exit pruning, skipping `powf()` when `weight < review_log2_odds`.
    #[must_use]
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ScoredPair intentionally stores match weight and probability in compact f32"
    )]
    pub fn score_pair_thresholded(
        &self,
        model: &ModelSpec,
        norm_cols: &NormalizedColumns,
        tf_table: &TfTable,
        left: RecordId,
        right: RecordId,
    ) -> Option<ScoredPair> {
        let mut weight = self.prior_log2_odds;
        let mut vetoed = false;

        for (idx, rule) in model.comparisons.iter().enumerate() {
            // Safe early exit: only when no remaining rule can trigger a hard veto and even the
            // maximum possible remaining BF + TF boost (`+12.0` per TF rule) cannot reach `review_log2_odds`.
            if !self.suffix_has_veto[idx] && weight + self.suffix_max_weight[idx] + 1e-9 < self.review_log2_odds {
                return None;
            }
            let a = norm_cols.get(idx, left);
            let b = norm_cols.get(idx, right);
            let ev = if rule.comparator == ComparatorKind::CosineVector && norm_cols.vector_col(idx).is_some() {
                evaluate_cosine_similarity(rule, norm_cols.cosine_pair(idx, left, right))
            } else {
                evaluate_comparison_ext(
                    rule,
                    a,
                    b,
                    norm_cols.is_valid_iin(idx, left),
                    norm_cols.is_valid_iin(idx, right),
                    norm_cols.get_swap(idx, left),
                    norm_cols.get_swap(idx, right),
                )
            };
            if ev.vetoed {
                vetoed = true;
                break;
            }
            if let Some(lv_idx) = ev.level_idx {
                let bf = self.base_bf[idx][lv_idx];
                if self.has_tf[idx] {
                    let lv = &rule.levels[lv_idx];
                    let (_, tf_adj) = compute_tf_adjustment_log2(lv, tf_table.per_comparison.get(idx), a, b);
                    weight += bf + tf_adj;
                } else {
                    weight += bf;
                }
            }
        }

        if vetoed {
            return Some(ScoredPair { left, right, weight: weight as f32, probability: 0.0, vetoed: true });
        }
        if weight < self.review_log2_odds {
            return None;
        }
        let prob = log2_odds_to_prob(weight);
        if (prob as f32) < (model.review_threshold as f32) {
            return None;
        }
        Some(ScoredPair { left, right, weight: weight as f32, probability: prob as f32, vetoed: false })
    }

    /// Score a pair unconditionally (returning `ScoredPair` even below `review_threshold`).
    #[must_use]
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ScoredPair intentionally stores match weight and probability in compact f32"
    )]
    pub fn score_pair(
        &self,
        model: &ModelSpec,
        norm_cols: &NormalizedColumns,
        tf_table: &TfTable,
        left: RecordId,
        right: RecordId,
    ) -> ScoredPair {
        let mut weight = self.prior_log2_odds;
        let mut vetoed = false;

        for (idx, rule) in model.comparisons.iter().enumerate() {
            let a = norm_cols.get(idx, left);
            let b = norm_cols.get(idx, right);
            let ev = if rule.comparator == ComparatorKind::CosineVector && norm_cols.vector_col(idx).is_some() {
                evaluate_cosine_similarity(rule, norm_cols.cosine_pair(idx, left, right))
            } else {
                evaluate_comparison_ext(
                    rule,
                    a,
                    b,
                    norm_cols.is_valid_iin(idx, left),
                    norm_cols.is_valid_iin(idx, right),
                    norm_cols.get_swap(idx, left),
                    norm_cols.get_swap(idx, right),
                )
            };
            if ev.vetoed {
                vetoed = true;
                break;
            }
            if let Some(lv_idx) = ev.level_idx {
                let bf = self.base_bf[idx][lv_idx];
                if self.has_tf[idx] {
                    let lv = &rule.levels[lv_idx];
                    let (_, tf_adj) = compute_tf_adjustment_log2(lv, tf_table.per_comparison.get(idx), a, b);
                    weight += bf + tf_adj;
                } else {
                    weight += bf;
                }
            }
        }

        let prob = if vetoed { 0.0 } else { log2_odds_to_prob(weight) };
        ScoredPair { left, right, weight: weight as f32, probability: prob as f32, vetoed }
    }
}

/// Fast batch pair scoring returning `(weight, probability, vetoed)` without allocating Waterfall strings.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "ScoredPair intentionally stores match weight and probability in compact f32"
)]
pub fn score_pair_fast(
    model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    tf_table: &TfTable,
    left: RecordId,
    right: RecordId,
) -> ScoredPair {
    let mut weight = prob_to_log2_odds(model.prior_lambda);
    let mut vetoed = false;

    for (idx, rule) in model.comparisons.iter().enumerate() {
        let a = norm_cols.get(idx, left);
        let b = norm_cols.get(idx, right);
        let ev = evaluate_comparison_ext(
            rule,
            a,
            b,
            norm_cols.is_valid_iin(idx, left),
            norm_cols.is_valid_iin(idx, right),
            norm_cols.get_swap(idx, left),
            norm_cols.get_swap(idx, right),
        );
        if ev.vetoed {
            vetoed = true;
            break;
        }
        if let Some(lv_idx) = ev.level_idx {
            let lv = &rule.levels[lv_idx];
            let base_bf = (lv.m.clamp(1e-9, 1.0 - 1e-9) / lv.u.clamp(1e-9, 1.0 - 1e-9)).log2();
            let (_, tf_adj) = compute_tf_adjustment_log2(lv, tf_table.per_comparison.get(idx), a, b);
            weight += base_bf + tf_adj;
        }
    }

    let prob = if vetoed { 0.0 } else { log2_odds_to_prob(weight) };
    ScoredPair { left, right, weight: weight as f32, probability: prob as f32, vetoed }
}

/// Produce a full per-field Waterfall explanation comparing two pre-normalized record slices.
#[must_use]
#[expect(clippy::too_many_arguments, reason = "public slice-based Waterfall explainer avoids extra wrapper struct")]
pub fn explain_pair_slices(
    model: &ModelSpec,
    tf_table: Option<&TfTable>,
    left_id: &str,
    right_id: &str,
    left_norm: &[&str],
    right_norm: &[&str],
    left_raw: &[&str],
    right_raw: &[&str],
) -> MatchExplanation {
    let tf_refs: Vec<Option<TfColRef<'_>>> = (0..model.comparisons.len())
        .map(|i| tf_table.and_then(|t| t.per_comparison.get(i)).map(TfColRef::Map))
        .collect();
    explain_pair_slices_ext(model, &tf_refs, left_id, right_id, left_norm, right_norm, left_raw, right_raw, &[], &[])
}

/// Produce a full per-field Waterfall explanation with optional zero-copy [`TfColRef`] slices and
/// optional normalized `swap_column` slices.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "public extended Waterfall explainer accepts pre-normalized and swap slices"
)]
pub fn explain_pair_slices_ext(
    model: &ModelSpec,
    tf_cols: &[Option<TfColRef<'_>>],
    left_id: &str,
    right_id: &str,
    left_norm: &[&str],
    right_norm: &[&str],
    left_raw: &[&str],
    right_raw: &[&str],
    left_swap: &[Option<&str>],
    right_swap: &[Option<&str>],
) -> MatchExplanation {
    let prior_log2_odds = prob_to_log2_odds(model.prior_lambda);
    let mut cumulative = prior_log2_odds;
    let mut steps = Vec::with_capacity(model.comparisons.len());
    let mut vetoed = false;
    let mut veto_reason = None;

    for (idx, rule) in model.comparisons.iter().enumerate() {
        let a = left_norm.get(idx).copied().unwrap_or("");
        let b = right_norm.get(idx).copied().unwrap_or("");
        let ra = left_raw.get(idx).copied().unwrap_or(a);
        let rb = right_raw.get(idx).copied().unwrap_or(b);
        let sa = left_swap.get(idx).copied().flatten();
        let sb = right_swap.get(idx).copied().flatten();

        let ev = evaluate_comparison_ext(rule, a, b, None, None, sa, sb);
        if let Some(lv_idx) = ev.level_idx {
            let lv = &rule.levels[lv_idx];
            let base_bf = (lv.m.clamp(1e-9, 1.0 - 1e-9) / lv.u.clamp(1e-9, 1.0 - 1e-9)).log2();
            let tf_col = tf_cols.get(idx).copied().flatten();
            let (tf_val, tf_adj) = compute_tf_adjustment_log2_ref(lv, tf_col, a, b);
            let step_bf = if ev.vetoed { -40.0 } else { base_bf + tf_adj };
            cumulative += step_bf;
            if ev.vetoed && !vetoed {
                vetoed = true;
                veto_reason = Some(format!("{}: {}", rule.name, ev.veto_tag.unwrap_or("cannot_link")));
            }
            steps.push(WaterfallStep {
                comparison: rule.name.clone(),
                column: rule.column.clone(),
                left_value: ra.to_string(),
                right_value: rb.to_string(),
                level_label: lv.label.clone(),
                similarity: ev.metric,
                is_null: false,
                m: lv.m,
                u: lv.u,
                tf_value: tf_val,
                tf_adjustment_log2: tf_adj,
                bayes_factor_log2: step_bf,
                cumulative_log2_odds: cumulative,
                vetoed: ev.vetoed,
            });
        } else {
            steps.push(WaterfallStep {
                comparison: rule.name.clone(),
                column: rule.column.clone(),
                left_value: ra.to_string(),
                right_value: rb.to_string(),
                level_label: "null".to_string(),
                similarity: None,
                is_null: true,
                m: 1.0,
                u: 1.0,
                tf_value: None,
                tf_adjustment_log2: 0.0,
                bayes_factor_log2: 0.0,
                cumulative_log2_odds: cumulative,
                vetoed: false,
            });
        }
    }

    let match_probability = if vetoed { 0.0 } else { log2_odds_to_prob(cumulative) };
    let decision = if vetoed {
        MatchDecision::Vetoed
    } else if match_probability >= model.match_threshold {
        MatchDecision::Match
    } else if match_probability >= model.review_threshold {
        MatchDecision::PossibleMatch
    } else {
        MatchDecision::NonMatch
    };

    MatchExplanation {
        left_id: left_id.to_string(),
        right_id: right_id.to_string(),
        prior_lambda: model.prior_lambda,
        prior_log2_odds,
        steps,
        match_weight: cumulative,
        match_probability,
        decision,
        veto_reason,
    }
}

/// Parse a JSON object string into a `HashMap<String, String>`, coercing numbers, booleans,
/// and nulls (`""`) cleanly instead of rejecting non-string JSON scalar fields.
///
/// # Errors
///
/// Returns an error string if `raw` is not valid JSON or its top-level value is not a JSON object.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), String> {
/// use rmatch_core::scoring::parse_record_json_map;
///
/// let rec = parse_record_json_map(r#"{"name":"Nurlan","phone":77015551234,"iin":null}"#)?;
/// assert_eq!(rec.get("name").map(String::as_str), Some("Nurlan"));
/// assert_eq!(rec.get("phone").map(String::as_str), Some("77015551234"));
/// assert_eq!(rec.get("iin").map(String::as_str), Some(""));
/// # Ok(())
/// # }
/// ```
pub fn parse_record_json_map(raw: &str) -> Result<HashMap<String, String>, String> {
    let val: serde_json::Value = serde_json::from_str(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    json_value_to_record_map(&val)
}

/// Convert a [`serde_json::Value`] JSON object into a `HashMap<String, String>`,
/// coercing nulls to `""` and numbers/booleans via `to_string()`.
///
/// # Errors
///
/// Returns an error string if `val` is not a JSON object.
pub fn json_value_to_record_map(val: &serde_json::Value) -> Result<HashMap<String, String>, String> {
    let obj = val.as_object().ok_or_else(|| "expected JSON object".to_string())?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        let s = match v {
            serde_json::Value::Null => String::new(),
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(arr) if arr.is_empty() => String::new(),
            serde_json::Value::Object(obj) if obj.is_empty() => String::new(),
            other => other.to_string(),
        };
        map.insert(k.clone(), s);
    }
    Ok(map)
}

/// Explain a pair of arbitrary JSON/map records under `model` (with optional `TfTable`).
#[must_use]
#[expect(clippy::implicit_hasher, reason = "public record explainer accepts standard HashMap<String, String>")]
pub fn explain_record_maps(
    model: &ModelSpec,
    tf_table: Option<&TfTable>,
    left_id: &str,
    left: &HashMap<String, String>,
    right_id: &str,
    right: &HashMap<String, String>,
) -> MatchExplanation {
    let tf_refs: Vec<Option<TfColRef<'_>>> = (0..model.comparisons.len())
        .map(|i| tf_table.and_then(|t| t.per_comparison.get(i)).map(TfColRef::Map))
        .collect();
    explain_record_maps_tf(model, &tf_refs, left_id, left, right_id, right)
}

/// Explain a pair of arbitrary JSON/map records under `model` using zero-copy [`TfColRef`] slices.
#[must_use]
#[expect(clippy::implicit_hasher, reason = "public record explainer accepts standard HashMap<String, String>")]
pub fn explain_record_maps_tf(
    model: &ModelSpec,
    tf_cols: &[Option<TfColRef<'_>>],
    left_id: &str,
    left: &HashMap<String, String>,
    right_id: &str,
    right: &HashMap<String, String>,
) -> MatchExplanation {
    let mut ln: Vec<Cow<'_, str>> = Vec::with_capacity(model.comparisons.len());
    let mut rn: Vec<Cow<'_, str>> = Vec::with_capacity(model.comparisons.len());
    let mut lr = Vec::with_capacity(model.comparisons.len());
    let mut rr = Vec::with_capacity(model.comparisons.len());
    let mut ls_owned: Vec<Option<Cow<'_, str>>> = Vec::with_capacity(model.comparisons.len());
    let mut rs_owned: Vec<Option<Cow<'_, str>>> = Vec::with_capacity(model.comparisons.len());
    for rule in &model.comparisons {
        let a_raw = left.get(&rule.column).map_or("", String::as_str);
        let b_raw = right.get(&rule.column).map_or("", String::as_str);
        lr.push(a_raw);
        rr.push(b_raw);
        ln.push(normalize_value_cow(a_raw, rule.normalizer));
        rn.push(normalize_value_cow(b_raw, rule.normalizer));
        if let Some(ref swap_col) = rule.swap_column {
            let left_swap_raw = left.get(swap_col).map_or("", String::as_str);
            let right_swap_raw = right.get(swap_col).map_or("", String::as_str);
            ls_owned.push(Some(normalize_value_cow(left_swap_raw, rule.normalizer)));
            rs_owned.push(Some(normalize_value_cow(right_swap_raw, rule.normalizer)));
        } else {
            ls_owned.push(None);
            rs_owned.push(None);
        }
    }
    let ln_ref: Vec<&str> = ln.iter().map(Cow::as_ref).collect();
    let rn_ref: Vec<&str> = rn.iter().map(Cow::as_ref).collect();
    let left_swap_ref: Vec<Option<&str>> = ls_owned.iter().map(|o| o.as_deref()).collect();
    let right_swap_ref: Vec<Option<&str>> = rs_owned.iter().map(|o| o.as_deref()).collect();
    explain_pair_slices_ext(
        model,
        tf_cols,
        left_id,
        right_id,
        &ln_ref,
        &rn_ref,
        &lr,
        &rr,
        &left_swap_ref,
        &right_swap_ref,
    )
}

/// Configuration for Multi-Pass Expectation-Maximization (EM) training (unsupervised or semi-supervised).
#[derive(Debug, Clone)]
pub struct EmConfig {
    pub max_iters: usize,
    pub convergence_tol: f64,
    pub u_sample_pairs: usize,
    pub max_em_pairs_per_pass: usize,
    pub seed: u64,
    pub memory_budget_mb: usize,
    /// Optional labeled pairs `(left, right, is_match)` for semi-supervised `m`/`u` anchoring and threshold calibration.
    pub labeled_pairs: Vec<(RecordId, RecordId, bool)>,
    /// Weight multiplier applied to each labeled pair when anchoring `m`/`u` estimates (default `1.0`).
    pub labeled_weight: f64,
}

impl Default for EmConfig {
    fn default() -> Self {
        Self {
            max_iters: 25,
            convergence_tol: 1e-4,
            u_sample_pairs: 200_000,
            max_em_pairs_per_pass: 50_000,
            seed: 42,
            memory_budget_mb: 256,
            labeled_pairs: Vec::new(),
            labeled_weight: 1.0,
        }
    }
}

/// Diagnostics for one EM training pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmPassReport {
    pub pass_name: String,
    pub pairs_used: usize,
    pub iterations: usize,
    pub final_delta: f64,
    pub estimated_lambda: f64,
    pub estimated_match_mass: f64,
}

/// Output of Multi-Pass EM parameter training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainReport {
    pub trained_model: ModelSpec,
    pub u_pairs_sampled: usize,
    pub passes: Vec<EmPassReport>,
    /// Pairwise F1 achieved on `EmConfig::labeled_pairs` when provided.
    #[serde(default)]
    pub validation_f1: Option<f64>,
    /// Optimal `match_threshold` calibrated on `EmConfig::labeled_pairs` when provided.
    #[serde(default)]
    pub calibrated_threshold: Option<f64>,
}

/// Estimate Fellegi-Sunter `u` probabilities via random pair sampling and `m` probabilities + `lambda`
/// via Multi-Pass Expectation-Maximization conditioned on each blocking rule.
///
/// # Errors
///
/// Returns [`io::ErrorKind::InvalidData`] if `base_model` fails validation, or an I/O error if
/// disk-spilled blocking fails during training.
pub fn train_em(table: &RecordTable, base_model: &ModelSpec, cfg: &EmConfig) -> io::Result<TrainReport> {
    base_model.validate()?;
    if table.len() < 2 {
        return Ok(TrainReport {
            trained_model: base_model.clone(),
            u_pairs_sampled: 0,
            passes: Vec::new(),
            validation_f1: None,
            calibrated_threshold: None,
        });
    }
    let norm_cols = NormalizedColumns::build(table, base_model);
    train_em_with_norm(table, base_model, &norm_cols, cfg)
}

/// Same as [`train_em`], reusing pre-normalized comparison columns to avoid normalizing large tables twice.
///
/// # Errors
///
/// Returns [`io::ErrorKind::InvalidData`] if `base_model` fails validation, or an I/O error if
/// disk-spilled blocking fails during training.
#[expect(
    clippy::too_many_lines,
    reason = "multi-pass EM coordinates u-sampling, per-pass E/M updates, and calibration"
)]
#[expect(clippy::cast_possible_truncation, reason = "EM level indices and bounded candidate counts fit in u8/u32")]
#[expect(
    clippy::cast_precision_loss,
    reason = "EM expectations, F1 calibration, and probability ratios intentionally use f64"
)]
pub fn train_em_with_norm(
    table: &RecordTable,
    base_model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    cfg: &EmConfig,
) -> io::Result<TrainReport> {
    base_model.validate()?;
    let n = table.len();
    let mut model = base_model.clone();
    if n < 2 {
        return Ok(TrainReport {
            trained_model: model,
            u_pairs_sampled: 0,
            passes: Vec::new(),
            validation_f1: None,
            calibrated_threshold: None,
        });
    }

    let n_comp = model.comparisons.len();

    // 1. Estimate u-probabilities via deterministic random pair sampling (parallelized on native targets)
    let mut u_counts: Vec<Vec<f64>> = model
        .comparisons
        .iter()
        .map(|c| vec![0.5; c.levels.len()]) // Jeffreys/Laplace smoothing prevents 0 probabilities
        .collect();
    let mut u_totals = vec![0.0f64; n_comp];

    let max_possible: u64 = if model.link_mode == LinkMode::LinkOnly {
        let mut src_counts: FastMap<u16, u64> = FastMap::default();
        for &sid in table.source_ids() {
            *src_counts.entry(sid.0).or_insert(0) += 1;
        }
        let counts: Vec<u64> = src_counts.into_values().collect();
        let mut total = 0u64;
        for i in 0..counts.len() {
            for j in (i + 1)..counts.len() {
                total = total.saturating_add(counts[i].saturating_mul(counts[j]));
            }
        }
        total
    } else {
        (n as u64).saturating_mul((n - 1) as u64) / 2
    };
    let target_samples = (cfg.u_sample_pairs as u64).min(max_possible) as usize;
    let sampled =
        sample_u_probabilities(table, &model, norm_cols, target_samples, cfg.seed, &mut u_counts, &mut u_totals);

    // Semi-supervised anchoring: split valid labeled pairs into an 80/20 deterministic stratified
    // train/validation split when >= 5 positives and >= 5 negatives are available so validation_f1
    // and threshold calibration avoid in-sample leakage.
    let mut valid_pos: Vec<(RecordId, RecordId)> = Vec::new();
    let mut valid_neg: Vec<(RecordId, RecordId)> = Vec::new();
    for &(la, lb, is_match) in &cfg.labeled_pairs {
        if la == lb || la.as_usize() >= n || lb.as_usize() >= n {
            continue;
        }
        if is_match {
            valid_pos.push((la, lb));
        } else {
            valid_neg.push((la, lb));
        }
    }
    let use_holdout = valid_pos.len() >= 5 && valid_neg.len() >= 5;
    let mut train_labeled: Vec<(RecordId, RecordId, bool)> = Vec::with_capacity(valid_pos.len() + valid_neg.len());
    let mut val_labeled: Vec<(RecordId, RecordId, bool)> = Vec::new();
    for (idx, &(a, b)) in valid_pos.iter().enumerate() {
        if use_holdout && idx % 5 == 0 {
            val_labeled.push((a, b, true));
        } else {
            train_labeled.push((a, b, true));
            if !use_holdout {
                val_labeled.push((a, b, true));
            }
        }
    }
    for (idx, &(a, b)) in valid_neg.iter().enumerate() {
        if use_holdout && idx % 5 == 0 {
            val_labeled.push((a, b, false));
        } else {
            train_labeled.push((a, b, false));
            if !use_holdout {
                val_labeled.push((a, b, false));
            }
        }
    }

    let mut sup_m_counts: Vec<Vec<f64>> = model.comparisons.iter().map(|c| vec![0.0; c.levels.len()]).collect();
    let mut sup_m_totals = vec![0.0f64; n_comp];
    let label_w = if cfg.labeled_weight.is_finite() && cfg.labeled_weight > 0.0 { cfg.labeled_weight } else { 1.0 };
    let labeled_pos_count = valid_pos.len();
    let labeled_neg_count = valid_neg.len();
    for &(la, lb, is_match) in &train_labeled {
        for (c_idx, rule) in model.comparisons.iter().enumerate() {
            let ev = evaluate_comparison_ext(
                rule,
                norm_cols.get(c_idx, la),
                norm_cols.get(c_idx, lb),
                norm_cols.is_valid_iin(c_idx, la),
                norm_cols.is_valid_iin(c_idx, lb),
                norm_cols.get_swap(c_idx, la),
                norm_cols.get_swap(c_idx, lb),
            );
            if let Some(lv) = ev.level_idx {
                if is_match {
                    sup_m_counts[c_idx][lv] += label_w;
                    sup_m_totals[c_idx] += label_w;
                } else {
                    u_counts[c_idx][lv] += label_w;
                    u_totals[c_idx] += label_w;
                }
            }
        }
    }

    if sampled + labeled_neg_count >= 20 {
        for (c_idx, rule) in model.comparisons.iter_mut().enumerate() {
            let denom = u_totals[c_idx] + 0.5 * rule.levels.len() as f64;
            if denom > 5.0 {
                for (lv_idx, lv) in rule.levels.iter_mut().enumerate() {
                    let est = (u_counts[c_idx][lv_idx] / denom).clamp(1e-9, 1.0 - 1e-9);
                    // Blend lightly with prior u for rare exact-ID rules so small samples don't inflate u too aggressively
                    lv.u = if rule.comparator == ComparatorKind::IinBin && lv_idx == 0 {
                        est.min(lv.u * 5.0).max(1e-9)
                    } else {
                        est
                    };
                }
                normalize_level_probs(&mut rule.levels, false);
            }
        }
    }

    // 2. Multi-Pass Conditional EM: run EM separately per blocking rule, excluding blocked columns from
    //    both the E-step (since pass_lambda absorbs P(match | blocking_rule)) and the M-step.
    let mut m_accum: Vec<Vec<f64>> = model.comparisons.iter().map(|c| vec![0.0; c.levels.len()]).collect();
    let mut m_weight_sum: Vec<f64> = vec![0.0; n_comp];
    let mut pass_reports = Vec::with_capacity(model.blocking.len());
    let mut scaled_pass_matches: Vec<f64> = Vec::with_capacity(model.blocking.len());

    let block_cfg = BlockingConfig::default().with_memory_budget_mb(cfg.memory_budget_mb);
    let block_cfg = BlockingConfig { link_mode: model.link_mode, ..block_cfg };

    for (b_idx, b_rule) in model.blocking.iter().enumerate() {
        // Uniform deterministic reservoir sample over all pairs emitted by this blocking pass
        let cap = cfg.max_em_pairs_per_pass.max(1);
        let mut pairs: Vec<(RecordId, RecordId)> = Vec::with_capacity(cap.min(65_536));
        let mut total_pass_pairs = 0u64;
        let mut rng = splitmix64(cfg.seed ^ ((b_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let single_rule = std::slice::from_ref(b_rule);
        crate::blocking::generate_candidate_pairs_with_norm(
            table,
            single_rule,
            &block_cfg,
            Some(norm_cols),
            |a, b| {
                total_pass_pairs += 1;
                if pairs.len() < cap {
                    pairs.push((a, b));
                } else {
                    rng = splitmix64(rng);
                    let slot = (rng % total_pass_pairs) as usize;
                    if slot < cap {
                        pairs[slot] = (a, b);
                    }
                }
            },
        )?;

        if pairs.len() < 4 {
            pass_reports.push(EmPassReport {
                pass_name: b_rule.name().to_string(),
                pairs_used: pairs.len(),
                iterations: 0,
                final_delta: 0.0,
                estimated_lambda: model.prior_lambda,
                estimated_match_mass: 0.0,
            });
            continue;
        }

        let blocked_cols = b_rule.columns();
        let fixed: Vec<bool> =
            model.comparisons.iter().map(|c| blocked_cols.iter().any(|bc| *bc == c.column)).collect();
        let unblocked_count = fixed.iter().filter(|&&f| !f).count();
        if unblocked_count == 0 {
            pass_reports.push(EmPassReport {
                pass_name: b_rule.name().to_string(),
                pairs_used: pairs.len(),
                iterations: 0,
                final_delta: 0.0,
                estimated_lambda: model.prior_lambda,
                estimated_match_mass: 0.0,
            });
            continue;
        }

        // Precompute level vectors: u8::MAX = null
        let mut gamma_mat: Vec<u8> = vec![u8::MAX; pairs.len() * n_comp];
        let mut veto_vec: Vec<bool> = vec![false; pairs.len()];
        for (p_idx, &(a, b)) in pairs.iter().enumerate() {
            for (c_idx, rule) in model.comparisons.iter().enumerate() {
                if fixed[c_idx] {
                    continue;
                }
                let ev = evaluate_comparison_ext(
                    rule,
                    norm_cols.get(c_idx, a),
                    norm_cols.get(c_idx, b),
                    norm_cols.is_valid_iin(c_idx, a),
                    norm_cols.is_valid_iin(c_idx, b),
                    norm_cols.get_swap(c_idx, a),
                    norm_cols.get_swap(c_idx, b),
                );
                if ev.vetoed {
                    veto_vec[p_idx] = true;
                }
                if let Some(lv) = ev.level_idx {
                    gamma_mat[p_idx * n_comp + c_idx] = lv as u8;
                }
            }
        }

        let mut pass_m: Vec<Vec<f64>> =
            model.comparisons.iter().map(|c| c.levels.iter().map(|l| l.m).collect()).collect();
        let pass_u: Vec<Vec<f64>> = model.comparisons.iter().map(|c| c.levels.iter().map(|l| l.u).collect()).collect();
        let mut pass_lambda = 0.25_f64;
        let mut posteriors = vec![0.0_f64; pairs.len()];
        let mut iters = 0usize;
        let mut last_delta = 0.0_f64;

        for iter in 0..cfg.max_iters {
            iters = iter + 1;
            // Precompute log2(m / u) table once per iteration instead of calling log2() per pair.
            let bf_table: Vec<Vec<f64>> = (0..n_comp)
                .map(|c_idx| {
                    if fixed[c_idx] {
                        Vec::new()
                    } else {
                        pass_m[c_idx]
                            .iter()
                            .zip(pass_u[c_idx].iter())
                            .map(|(&m, &u)| (m.clamp(1e-9, 1.0 - 1e-9) / u.clamp(1e-9, 1.0 - 1e-9)).log2())
                            .collect()
                    }
                })
                .collect();
            // Conditional E-step: exclude blocked columns (`fixed[c_idx]`) because `pass_lambda`
            // already represents P(match | blocking_rule).
            let mut match_mass = 0.0_f64;
            let prior_odds = prob_to_log2_odds(pass_lambda);
            for p_idx in 0..pairs.len() {
                if veto_vec[p_idx] {
                    posteriors[p_idx] = 0.0;
                    continue;
                }
                let mut log_odds = prior_odds;
                let base = p_idx * n_comp;
                for c_idx in 0..n_comp {
                    if fixed[c_idx] {
                        continue;
                    }
                    let lv = gamma_mat[base + c_idx];
                    if lv != u8::MAX {
                        log_odds += bf_table[c_idx][lv as usize];
                    }
                }
                let g = log2_odds_to_prob(log_odds);
                posteriors[p_idx] = g;
                match_mass += g;
            }

            // M-step
            let new_lambda = (match_mass / pairs.len() as f64).clamp(1e-4, 0.99);
            let mut max_delta = (new_lambda - pass_lambda).abs();
            pass_lambda = new_lambda;

            for c_idx in 0..n_comp {
                if fixed[c_idx] {
                    continue;
                }
                let k = pass_m[c_idx].len();
                let mut num = vec![0.1_f64; k];
                let mut den = 0.1 * k as f64;
                let mut raw_mass = 0.0_f64;
                for p_idx in 0..pairs.len() {
                    let lv = gamma_mat[p_idx * n_comp + c_idx];
                    if lv != u8::MAX {
                        let g = posteriors[p_idx];
                        num[lv as usize] += g;
                        den += g;
                        raw_mass += g;
                    }
                }
                if raw_mass > 1.0 {
                    for lv in 0..k {
                        let next_m = (num[lv] / den).clamp(1e-4, 1.0 - 1e-4);
                        max_delta = max_delta.max((next_m - pass_m[c_idx][lv]).abs());
                        pass_m[c_idx][lv] = next_m;
                    }
                    let sum: f64 = pass_m[c_idx].iter().sum();
                    for v in &mut pass_m[c_idx] {
                        *v /= sum;
                    }
                }
            }
            last_delta = max_delta;
            if max_delta < cfg.convergence_tol {
                break;
            }
        }

        let match_mass: f64 = posteriors.iter().sum();
        let scale = (total_pass_pairs as f64) / (pairs.len() as f64);
        let scaled_matches = match_mass * scale;
        if match_mass >= 1.0 {
            scaled_pass_matches.push(scaled_matches);
            for c_idx in 0..n_comp {
                if !fixed[c_idx] {
                    for lv in 0..pass_m[c_idx].len() {
                        m_accum[c_idx][lv] += pass_m[c_idx][lv] * scaled_matches;
                    }
                    m_weight_sum[c_idx] += scaled_matches;
                }
            }
        }

        pass_reports.push(EmPassReport {
            pass_name: b_rule.name().to_string(),
            pairs_used: pairs.len(),
            iterations: iters,
            final_delta: last_delta,
            estimated_lambda: pass_lambda,
            estimated_match_mass: scaled_matches,
        });
    }

    // Merge estimated m-probabilities across passes + optional semi-supervised labeled matches
    for (c_idx, rule) in model.comparisons.iter_mut().enumerate() {
        let sup_tot = sup_m_totals[c_idx];
        if sup_tot > 0.0 {
            let k = rule.levels.len() as f64;
            let sup_denom = sup_tot + 0.1 * k;
            // Respect configured `labeled_weight` directly (`sup_tot = sum(labeled_weight)`).
            let sup_weight = sup_tot;
            for lv_idx in 0..rule.levels.len() {
                let sup_p = ((sup_m_counts[c_idx][lv_idx] + 0.1) / sup_denom).clamp(1e-6, 1.0 - 1e-6);
                m_accum[c_idx][lv_idx] += sup_p * sup_weight;
            }
            m_weight_sum[c_idx] += sup_weight;
        }
        if m_weight_sum[c_idx] > 0.0 {
            for (lv_idx, lv) in rule.levels.iter_mut().enumerate() {
                lv.m = (m_accum[c_idx][lv_idx] / m_weight_sum[c_idx]).clamp(1e-9, 1.0 - 1e-9);
            }
            normalize_level_probs(&mut rule.levels, true);
        }
    }

    // Estimate global prior lambda from scaled expected matches (taking max across blocking passes as a
    // conservative lower bound on total true matches, clamped to a reasonable range).
    let est_matches: f64 = scaled_pass_matches.into_iter().fold(0.0_f64, f64::max);
    if max_possible > 0 && est_matches > 0.5 {
        model.prior_lambda = (est_matches / max_possible as f64).clamp(1e-11, 0.25);
    }

    // Optional threshold calibration on held-out labeled validation pairs
    let mut validation_f1 = None;
    let mut calibrated_threshold = None;
    if labeled_pos_count > 0 && labeled_neg_count > 0 && !val_labeled.is_empty() {
        let tf_table = TfTable::build(norm_cols, &model);
        let scorer = CompiledScorer::compile(&model);
        let mut scored_labels: Vec<(f64, bool)> = Vec::with_capacity(val_labeled.len());
        for &(la, lb, is_match) in &val_labeled {
            let sp = scorer.score_pair(&model, norm_cols, &tf_table, la, lb);
            scored_labels.push((if sp.vetoed { 0.0 } else { f64::from(sp.probability) }, is_match));
        }
        let mut best_f1 = -1.0_f64;
        let mut best_th = model.match_threshold;
        for step in 50..=99 {
            let th = f64::from(step) / 100.0;
            let mut tp = 0u64;
            let mut fp = 0u64;
            let mut fn_cnt = 0u64;
            for &(prob, truth) in &scored_labels {
                let pred = prob >= th;
                match (pred, truth) {
                    (true, true) => tp += 1,
                    (true, false) => fp += 1,
                    (false, true) => fn_cnt += 1,
                    (false, false) => {}
                }
            }
            let denom = 2 * tp + fp + fn_cnt;
            let f1 = if denom == 0 { 0.0 } else { (2 * tp) as f64 / denom as f64 };
            if f1 > best_f1 + 1e-12
                || ((f1 - best_f1).abs() <= 1e-12
                    && (th - model.match_threshold).abs() < (best_th - model.match_threshold).abs())
            {
                best_f1 = f1;
                best_th = th;
            }
        }
        validation_f1 = Some(best_f1.max(0.0));
        calibrated_threshold = Some(best_th);
        if scored_labels.len() >= 10 {
            model.match_threshold = best_th;
            if model.review_threshold > model.match_threshold {
                model.review_threshold = (model.match_threshold * 0.7).clamp(0.1, model.match_threshold);
            }
        }
    }

    model.validate()?;
    Ok(TrainReport {
        trained_model: model,
        u_pairs_sampled: sampled,
        passes: pass_reports,
        validation_f1,
        calibrated_threshold,
    })
}

fn build_column_tf(col: &StringColumn) -> ColumnTf {
    let mut counts: FastMap<u64, u32> = FastMap::default();
    let mut total_non_null = 0u64;
    for r in 0..col.len() {
        let v = col.get(r);
        if !v.is_empty() {
            total_non_null += 1;
            let h = fnv1a_64(v.as_bytes());
            *counts.entry(h).or_insert(0) += 1;
        }
    }
    counts.retain(|_, c| *c > 1);
    ColumnTf { total_non_null, counts }
}

#[expect(
    clippy::too_many_lines,
    reason = "parallel and serial u-probability random pair sampling share one entry point"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "PRNG sampling indices and RecordTable row indices are bounded by table.len() <= u32::MAX"
)]
fn sample_u_probabilities(
    table: &RecordTable,
    model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    target_samples: usize,
    seed: u64,
    u_counts: &mut [Vec<f64>],
    u_totals: &mut [f64],
) -> usize {
    struct LinkSampler {
        buckets: Vec<Vec<u32>>,
        strata_cum: Vec<u64>,
        strata_pairs: Vec<(usize, usize)>,
        total_weight: u64,
    }
    let n = table.len();
    if target_samples == 0 || n < 2 {
        return 0;
    }

    // For LinkOnly mode, pre-group records by SourceId and build weighted cross-source pair strata
    // so severely imbalanced sources (e.g. 100 vs 10M rows) still reach `target_samples` in O(1)/draw.
    let link_sampler = if model.link_mode == LinkMode::LinkOnly {
        let mut by_src: FastMap<u16, Vec<u32>> = FastMap::default();
        for (i, &sid) in table.source_ids().iter().enumerate() {
            by_src.entry(sid.0).or_default().push(i as u32);
        }
        let mut sids: Vec<u16> = by_src.keys().copied().collect();
        sids.sort_unstable();
        let buckets: Vec<Vec<u32>> = sids.into_iter().filter_map(|s| by_src.remove(&s)).collect();
        if buckets.len() < 2 {
            return 0;
        }
        let mut strata_cum = Vec::new();
        let mut strata_pairs = Vec::new();
        let mut acc = 0u64;
        for i in 0..buckets.len() {
            for j in (i + 1)..buckets.len() {
                let w = (buckets[i].len() as u64).saturating_mul(buckets[j].len() as u64);
                if w > 0 {
                    acc = acc.saturating_add(w);
                    strata_cum.push(acc);
                    strata_pairs.push((i, j));
                }
            }
        }
        if acc == 0 {
            return 0;
        }
        Some(LinkSampler { buckets, strata_cum, strata_pairs, total_weight: acc })
    } else {
        None
    };

    let draw_pair = |rng: &mut u64| -> Option<(RecordId, RecordId)> {
        if let Some(ref ls) = link_sampler {
            *rng = splitmix64(*rng);
            let pick = *rng % ls.total_weight;
            let s_idx = ls.strata_cum.partition_point(|&c| c <= pick).min(ls.strata_pairs.len() - 1);
            let (bi, bj) = ls.strata_pairs[s_idx];
            *rng = splitmix64(*rng);
            let a = ls.buckets[bi][(*rng as usize) % ls.buckets[bi].len()];
            *rng = splitmix64(*rng);
            let b = ls.buckets[bj][(*rng as usize) % ls.buckets[bj].len()];
            Some((RecordId(a), RecordId(b)))
        } else {
            *rng = splitmix64(*rng);
            let a = (*rng as usize) % n;
            *rng = splitmix64(*rng);
            let mut b = (*rng as usize) % (n - 1);
            if b >= a {
                b += 1;
            }
            Some((RecordId(a as u32), RecordId(b as u32)))
        }
    };

    #[cfg(not(target_family = "wasm"))]
    if target_samples >= 16_384 {
        let n_comp = model.comparisons.len();
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(16);
        if threads > 1 {
            let per_thread = target_samples.div_ceil(threads);
            let draw_ref = &draw_pair;
            let partials: Vec<(usize, Vec<Vec<f64>>, Vec<f64>)> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(threads);
                for t in 0..threads {
                    let t_target = per_thread.min(target_samples.saturating_sub(t * per_thread));
                    if t_target == 0 {
                        break;
                    }
                    let t_seed = splitmix64(seed ^ ((t as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                    handles.push(s.spawn(move || {
                        let mut lc: Vec<Vec<f64>> =
                            model.comparisons.iter().map(|c| vec![0.0; c.levels.len()]).collect();
                        let mut lt = vec![0.0f64; n_comp];
                        let mut rng = t_seed;
                        let mut sampled = 0usize;
                        for _ in 0..t_target {
                            let Some((ra, rb)) = draw_ref(&mut rng) else {
                                break;
                            };
                            sampled += 1;
                            for (c_idx, rule) in model.comparisons.iter().enumerate() {
                                let ev = evaluate_comparison_ext(
                                    rule,
                                    norm_cols.get(c_idx, ra),
                                    norm_cols.get(c_idx, rb),
                                    norm_cols.is_valid_iin(c_idx, ra),
                                    norm_cols.is_valid_iin(c_idx, rb),
                                    norm_cols.get_swap(c_idx, ra),
                                    norm_cols.get_swap(c_idx, rb),
                                );
                                if let Some(lv) = ev.level_idx {
                                    lc[c_idx][lv] += 1.0;
                                    lt[c_idx] += 1.0;
                                }
                            }
                        }
                        (sampled, lc, lt)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| match h.join() {
                        Ok(part) => part,
                        Err(payload) => std::panic::resume_unwind(payload),
                    })
                    .collect()
            });
            let mut total_sampled = 0usize;
            for (s_cnt, lc, lt) in partials {
                total_sampled += s_cnt;
                for c_idx in 0..n_comp {
                    u_totals[c_idx] += lt[c_idx];
                    for lv in 0..u_counts[c_idx].len() {
                        u_counts[c_idx][lv] += lc[c_idx][lv];
                    }
                }
            }
            return total_sampled;
        }
    }

    let mut rng = seed;
    let mut sampled = 0usize;
    for _ in 0..target_samples {
        let Some((ra, rb)) = draw_pair(&mut rng) else {
            break;
        };
        sampled += 1;
        for (c_idx, rule) in model.comparisons.iter().enumerate() {
            let ev = evaluate_comparison_ext(
                rule,
                norm_cols.get(c_idx, ra),
                norm_cols.get(c_idx, rb),
                norm_cols.is_valid_iin(c_idx, ra),
                norm_cols.is_valid_iin(c_idx, rb),
                norm_cols.get_swap(c_idx, ra),
                norm_cols.get_swap(c_idx, rb),
            );
            if let Some(lv) = ev.level_idx {
                u_counts[c_idx][lv] += 1.0;
                u_totals[c_idx] += 1.0;
            }
        }
    }
    sampled
}

fn normalize_level_probs(levels: &mut [ComparisonLevel], is_m: bool) {
    let sum: f64 = levels.iter().map(|l| if is_m { l.m } else { l.u }).sum();
    if sum > 0.0 {
        for l in levels {
            if is_m {
                l.m = (l.m / sum).clamp(1e-9, 1.0 - 1e-9);
            } else {
                l.u = (l.u / sum).clamp(1e-9, 1.0 - 1e-9);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::compute_iin_bin_check_digit;

    fn make_iin(prefix11: &str) -> String {
        let cd = compute_iin_bin_check_digit(prefix11).unwrap();
        format!("{prefix11}{cd}")
    }

    #[test]
    fn cannot_link_hard_veto_overrides_matching_name_and_phone() {
        let model = ModelSpec::default_person_kz();
        let iin_a = make_iin("90051430012");
        let iin_b = make_iin("90051430099");
        let left = HashMap::from([
            ("name".into(), "Нұрлан Ахметов".into()),
            ("iin_bin".into(), iin_a),
            ("dob".into(), "1990-05-14".into()),
            ("phone".into(), "+7 701 555 12 34".into()),
            ("city".into(), "Астана".into()),
        ]);
        let right = HashMap::from([
            ("name".into(), "Nurlan Akhmetov".into()),
            ("iin_bin".into(), iin_b),
            ("dob".into(), "14.05.1990".into()),
            ("phone".into(), "87015551234".into()),
            ("city".into(), "Astana".into()),
        ]);
        let expl = explain_record_maps(&model, None, "a", &left, "b", &right);
        assert_eq!(expl.decision, MatchDecision::Vetoed);
        assert_eq!(expl.match_probability, 0.0);
        assert!(expl.veto_reason.as_deref().unwrap_or("").contains("iin_bin"));
    }

    #[test]
    fn tf_adjustment_rewards_rare_names_over_common_names() {
        let model = ModelSpec::default_person_kz();
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("s0");
        // 50 records with common name "Ахметов Нұрлан", 2 with rare "Бекмухамбетов Ержан"
        for i in 0..50 {
            t.push_row(&format!("c{i}"), s, &["Ахметов Нұрлан", "", "1990-05-14", "", "Алматы"]);
        }
        t.push_row("r0", s, &["Бекмухамбетов Ержан", "", "1990-05-14", "", "Алматы"]);
        t.push_row("r1", s, &["Bekmukhambetov Yerzhan", "", "1990-05-14", "", "Almaty"]);

        let norm = NormalizedColumns::build(&t, &model);
        let tf = TfTable::build(&norm, &model);

        let common_score = score_pair_fast(&model, &norm, &tf, RecordId(0), RecordId(1));
        let rare_score = score_pair_fast(&model, &norm, &tf, RecordId(50), RecordId(51));
        assert!(
            rare_score.weight > common_score.weight + 2.0,
            "expected rare name weight ({}) > common name weight ({})",
            rare_score.weight,
            common_score.weight
        );
    }

    #[test]
    fn tf_table_binary_roundtrip() {
        let model = ModelSpec::default_person_kz();
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("s0");
        t.push_row("0", s, &["Ахметов Нұрлан", "", "1990-05-14", "77015551234", "Астана"]);
        t.push_row("1", s, &["Сериков Аскар", "", "1985-01-02", "77025551234", "Алматы"]);
        let norm = NormalizedColumns::build(&t, &model);
        let tf = TfTable::build(&norm, &model);
        let bytes = tf.to_bytes();
        let decoded = TfTable::from_bytes(&bytes).expect("decode TF");
        assert_eq!(decoded.per_comparison.len(), tf.per_comparison.len());
        assert_eq!(decoded.per_comparison[1].total_non_null, 2);
    }

    #[test]
    fn conditional_em_excludes_blocked_column_and_scales_prior_lambda() {
        let (table, _truth) = crate::pipeline::generate_synthetic_kz_dataset(600, 77);
        let model = ModelSpec::default_person_kz();
        let norm_cols = NormalizedColumns::build(&table, &model);
        let cfg = EmConfig { max_em_pairs_per_pass: 150, u_sample_pairs: 10_000, ..EmConfig::default() };
        let report = train_em_with_norm(&table, &model, &norm_cols, &cfg).expect("train em");
        assert!(report.u_pairs_sampled >= 5_000);
        // Prior lambda should reflect true match density rather than collapsing to 1e-5 floor
        assert!(
            report.trained_model.prior_lambda > 5e-4,
            "scaled prior_lambda should not collapse under sampling cap: {}",
            report.trained_model.prior_lambda
        );
    }

    #[test]
    fn iin_bin_dummy_invalid_ids_never_award_exact_match() {
        let model = ModelSpec::default_person_kz();
        let iin_rule = &model.comparisons[0];
        let ev0 = evaluate_comparison(iin_rule, "000000000000", "000000000000");
        assert_eq!(ev0.level_idx, None, "dummy all-zero IIN must be treated as null/invalid");
        assert!(!ev0.vetoed);
        let ev1 = evaluate_comparison(iin_rule, "111111111111", "111111111111");
        assert_eq!(ev1.level_idx, None, "dummy all-one IIN must be treated as null/invalid");
    }

    #[test]
    fn tf_table_prunes_singletons_and_guards_oom_n_cols() {
        let mut counts = FastMap::default();
        counts.insert(fnv1a_64(b"rare_once"), 1);
        counts.insert(fnv1a_64(b"common_val"), 10);
        let tf = TfTable { per_comparison: vec![ColumnTf { total_non_null: 100, counts }] };
        let bytes = tf.to_bytes();
        let decoded = TfTable::from_bytes(&bytes).expect("decode TF");
        assert_eq!(decoded.per_comparison[0].counts.len(), 1, "singleton entry must be pruned");
        assert_eq!(decoded.per_comparison[0].frequency("rare_once"), Some(0.01));
        assert_eq!(decoded.per_comparison[0].frequency("common_val"), Some(0.10));

        // Malicious n_cols = u32::MAX in 8-byte header must be rejected without OOM
        let mut bad = Vec::new();
        bad.extend_from_slice(&1u32.to_le_bytes());
        bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(TfTable::from_bytes(&bad).is_err());
    }

    #[test]
    fn compiled_scorer_swap_column_alias_and_semi_supervised_em() {
        // 1. Cross-column swap detection (first_name <-> surname)
        let model = ModelSpec::default_person_global();
        let mut t = RecordTable::new(vec!["first_name".into(), "surname".into(), "dob".into(), "email".into()]);
        let s = t.intern_source("s0");
        t.push_row("a", s, &["John", "Smith", "1990-05-14", "j.smith+work@gmail.com"]);
        t.push_row("b", s, &["Smith", "John", "1990-05-14", "jsmith@googlemail.com"]);
        let norm = NormalizedColumns::build(&t, &model);
        let tf = TfTable::build(&norm, &model);
        let compiled = CompiledScorer::compile(&model);
        let sp_fast = score_pair_fast(&model, &norm, &tf, RecordId(0), RecordId(1));
        let sp_comp = compiled.score_pair(&model, &norm, &tf, RecordId(0), RecordId(1));
        assert!((sp_fast.weight - sp_comp.weight).abs() < 1e-5);
        assert!(
            sp_comp.probability > 0.99,
            "swapped first/surname + folded email should match: {}",
            sp_comp.probability
        );
        let expl = explain_record_maps(&model, Some(&tf), "a", &t.row_map(RecordId(0)), "b", &t.row_map(RecordId(1)));
        assert_eq!(expl.decision, MatchDecision::Match);

        // 2. Semi-supervised EM with labeled pairs calibrates threshold & reports validation_f1
        let (kz_table, truth) = crate::pipeline::generate_synthetic_kz_dataset(200, 19);
        let kz_model = ModelSpec::default_person_kz();
        let kz_norm = NormalizedColumns::build(&kz_table, &kz_model);
        let mut labeled = Vec::new();
        for i in 0..kz_table.len() {
            for j in (i + 1)..kz_table.len().min(i + 6) {
                if truth[i] == truth[j] && labeled.len() < 20 {
                    labeled.push((RecordId(u32::try_from(i).unwrap()), RecordId(u32::try_from(j).unwrap()), true));
                }
            }
        }
        for i in 0..20 {
            let j = (i + 50) % kz_table.len();
            if truth[i] != truth[j] {
                labeled.push((RecordId(u32::try_from(i).unwrap()), RecordId(u32::try_from(j).unwrap()), false));
            }
        }
        let report = train_em_with_norm(
            &kz_table,
            &kz_model,
            &kz_norm,
            &EmConfig { labeled_pairs: labeled, u_sample_pairs: 4_000, ..EmConfig::default() },
        )
        .expect("semi-supervised em");
        assert!(report.validation_f1.unwrap_or(0.0) > 0.90, "validation_f1={:?}", report.validation_f1);
        assert!(report.calibrated_threshold.is_some());
    }

    #[test]
    fn tf_safe_suffix_pruning_matches_unpruned_on_rare_high_tf_boost_tokens() {
        // Construct a model where comparison 0 fails strongly (negative BF) and comparison 1 has high `u = 0.25`
        // (small base BF = log2(0.8 / 0.25) = +1.68) with `tf_adjustment = true, tf_weight = 1.0`.
        // On a 1,000-row corpus, a rare matching token (count = 2 -> tf = 0.002) gets a huge TF boost
        // log2(0.25 / 0.002) = +6.97! Without `+12.0` TF headroom in `suffix_max_weight`, early pruning
        // would falsely drop this match before ever reaching comparison 1.
        let toml_str = r#"
name = "tf_pruning_test"
prior_lambda = 0.05
match_threshold = 0.80
review_threshold = 0.50

[[blocking]]
kind = "equi"
name = "by_surname"
fields = [{ column = "surname", normalizer = "lower_trim" }]

[[comparisons]]
name = "city"
column = "city"
normalizer = "lower_trim"
comparator = "exact"
levels = [
    { label = "exact", threshold = 1.0, m = 0.90, u = 0.10 },
    { label = "else", m = 0.10, u = 0.90 },
]

[[comparisons]]
name = "surname"
column = "surname"
normalizer = "lower_trim"
comparator = "exact"
levels = [
    { label = "exact", threshold = 1.0, m = 0.80, u = 0.25, tf_adjustment = true, tf_weight = 1.0 },
    { label = "else", m = 0.20, u = 0.75 },
]
"#;
        let model = ModelSpec::from_toml_str(toml_str).unwrap();
        let mut t = RecordTable::new(vec!["city".into(), "surname".into()]);
        let s = t.intern_source("s0");
        // Two records with DIFFERENT cities (strong negative BF on comp 0) but the same RARE surname (high TF boost!)
        t.push_row("rare_a", s, &["astana", "ultra_rare_xyz_surname"]);
        t.push_row("rare_b", s, &["almaty", "ultra_rare_xyz_surname"]);
        // Fill 1,000 background rows with common surname so total_non_null = 1002 and rare tf = 2/1002
        for i in 0..1000 {
            t.push_row(&format!("bg_{i}"), s, &["astana", "common_smith"]);
        }

        let norm = NormalizedColumns::build(&t, &model);
        let tf = TfTable::build(&norm, &model);
        let compiled = CompiledScorer::compile(&model);

        // Verify the rare pair MUST survive pruning and match unpruned `score_pair` bit-for-bit!
        let unpruned = compiled.score_pair(&model, &norm, &tf, RecordId(0), RecordId(1));
        assert!(unpruned.probability > 0.50, "rare TF boost should lift pair above review_threshold: {unpruned:?}");
        let pruned = compiled
            .score_pair_thresholded(&model, &norm, &tf, RecordId(0), RecordId(1))
            .expect("TF-safe suffix_max_weight must NOT prematurely prune high-TF rare match");
        assert!((pruned.weight - unpruned.weight).abs() < 1e-6);
        assert!((pruned.probability - unpruned.probability).abs() < 1e-6);

        // Exhaustively verify 100% parity across a mix of rare, common, and mismatched pairs
        for i in 0..30u32 {
            for j in (i + 1)..30u32 {
                let u = compiled.score_pair(&model, &norm, &tf, RecordId(i), RecordId(j));
                let p = compiled.score_pair_thresholded(&model, &norm, &tf, RecordId(i), RecordId(j));
                let should_emit = u.vetoed || f64::from(u.probability) >= model.review_threshold;
                assert_eq!(
                    p.is_some(),
                    should_emit,
                    "parity mismatch on pair ({i}, {j}): unpruned={u:?}, pruned={p:?}"
                );
                if let Some(sp) = p {
                    assert!((sp.weight - u.weight).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn tf_table_from_bytes_rejects_overflow_and_truncation() {
        assert!(TfTable::from_bytes(&[]).is_err());
        assert!(TfTable::from_bytes(&[1, 0, 0, 0]).is_err());

        // n_cols = u32::MAX
        let mut huge_cols = Vec::new();
        huge_cols.extend_from_slice(&1u32.to_le_bytes());
        huge_cols.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(TfTable::from_bytes(&huge_cols).is_err());

        // 1 column with entry_count = u32::MAX (overflows entry_count * 12 on 32-bit, truncates on 64-bit)
        let mut huge_entries = Vec::new();
        huge_entries.extend_from_slice(&1u32.to_le_bytes());
        huge_entries.extend_from_slice(&1u32.to_le_bytes());
        huge_entries.extend_from_slice(&100u64.to_le_bytes());
        huge_entries.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(TfTable::from_bytes(&huge_entries).is_err());

        // 1 column with entry_count = 0x1555_5556 (overflows pos + needed on 32-bit)
        let mut wrap_entries = Vec::new();
        wrap_entries.extend_from_slice(&1u32.to_le_bytes());
        wrap_entries.extend_from_slice(&1u32.to_le_bytes());
        wrap_entries.extend_from_slice(&100u64.to_le_bytes());
        wrap_entries.extend_from_slice(&0x1555_5555u32.to_le_bytes());
        assert!(TfTable::from_bytes(&wrap_entries).is_err());
    }
}
