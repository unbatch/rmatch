//! Single-file zero-copy little-endian `mmap` binary index format (`RMATCH01`).
//!
//! # Layout
//!
//! ```text
//! [0..8]      magic = b"RMATCH01"
//! [8..12]     format_version = 1u32 (LE)
//! [12..16]    flags: u32 (LE; COMPAT_FLAG_CHECKSUM_CRC32C = 1 << 17)
//! [16..20]    record_count: u32 (LE)
//! [20..24]    cluster_count: u32 (LE)
//! [24..32]    created_at: i64 (LE, Unix seconds)
//! [32..36]    section_count: u32 (LE)
//! [36..40]    dataset_len: u32 (LE)
//! [40..40+d]  dataset UTF-8 bytes
//! [pad to 8]
//! [dir]       section_count * 40-byte entries:
//!               kind: u32, elem_size: u32, offset: u64, elem_len: u64, checksum: u64, flags: u64
//! [checksum]  header_dir_checksum: u64 (LE; CRC32C of [0..dir_end])
//! [pad to 64]
//! [sections]  64-byte aligned sections:
//!               ModelSection, TfDictSection, BlockingIndex (with 4 KiB page-fence table),
//!               CompactColumns, EntityMap, ColdAttrs, optional MetadataJson
//! ```

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
#[cfg(not(target_family = "wasm"))]
use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(not(target_family = "wasm"))]
use std::path::Path;
use std::sync::Arc;
#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(feature = "mmap")]
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::blocking::{BlockingStats, extract_index_blocking_postings, query_probe_hashes_for_rule, strip_stop_tokens};
use crate::cluster::{ClusterResult, ClusterSummary};
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
use crate::hash::crc32c_update;
use crate::hash::{FastSet, crc32c, fnv1a_64};
use crate::model::{BlockingRule, ModelSpec};
use crate::normalize::normalize_value_cow;
use crate::region::{Pod, Region, as_bytes};
use crate::scoring::{
    CompiledScorer, MatchDecision, MatchExplanation, NormalizedColumns, ScoredPair, TfColRef, TfTable,
    compute_tf_adjustment_log2_ref, evaluate_comparison_ext, explain_pair_slices_ext, log2_odds_to_prob,
};
use crate::storage::{ClusterId, RecordId, RecordTable};

/// File magic identifying an `RMATCH01` binary index.
pub const RMATCH_MAGIC: &[u8; 8] = b"RMATCH01";
/// Current `RMATCH01` binary format version.
pub const RMATCH_FORMAT_VERSION: u32 = 1;
/// Incompatible header flag indicating zero-copy POD TF sections (`41`–`43`) replace legacy
/// `TfDictSection` entries (ensures older v0.1 readers fail cleanly instead of mis-scoring TF).
pub const INCOMPAT_FLAG_POD_TF: u32 = 1 << 0;
/// Compatible header flag indicating CRC32C checksums.
pub const COMPAT_FLAG_CHECKSUM_CRC32C: u32 = 1 << 17;
/// Section directory flag marking an optional section.
pub const SECTION_OPTIONAL: u64 = 1 << 0;

/// 512 x 8-byte `u64` keys = 4 KiB (one OS/NVMe page per fence entry).
pub const BLOCK_FENCE_STRIDE: usize = 512;

const SECTION_ALIGN: u64 = 64;
const HEADER_FIXED_BYTES: usize = 40;
const DIR_ENTRY_BYTES: usize = 40;
const MAX_SECTION_COUNT: usize = 128;

/// Integrity verification level when opening an `RMATCH01` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyMode {
    /// Verify header checksum and every section's CRC32C checksum plus structural bounds.
    Full,
    /// Verify header checksum and structural section bounds (default).
    #[default]
    Structural,
    /// Verify header+directory checksum and section bounds only (`< 1 ms` open).
    #[serde(alias = "trusted")]
    HeaderOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum SectionKind {
    ModelSection = 1,
    TfDictSection = 2,
    BlockPassRanges = 3,
    BlockPostingKeys = 4,
    BlockFenceIndex = 5,
    BlockFenceRanges = 6,
    BlockPostingOff = 7,
    BlockPostingRecs = 8,
    RecordKeyBlob = 10,
    RecordKeyOff = 11,
    RecordKeyHashes = 12,
    RecordKeyIds = 13,
    RecordSourceIds = 14,
    NormColBlob = 15,
    NormColOff = 16,
    RecordToCluster = 20,
    ClusterOff = 21,
    ClusterMembers = 22,
    ClusterConfidence = 23,
    ColdAttrBlob = 30,
    ColdAttrOff = 31,
    SnmPassRanges = 32,
    SnmKeyBlob = 33,
    SnmKeyOff = 34,
    SnmRecs = 35,
    MetadataJson = 40,
    /// Optional zero-copy POD TF column metadata: `n_comp * 3` `u64` entries `[total_non_null, start_idx, end_idx]`.
    TfColMeta = 41,
    /// Optional zero-copy POD sorted TF value hashes (`u64`, pruned to `count > 1`).
    TfHashes = 42,
    /// Optional zero-copy POD TF counts (`u32`, parallel to `TfHashes`).
    TfCounts = 43,
    /// Optional persistent monotonic entity IDs (`u64`, length `cluster_count`).
    ClusterPersistentIds = 44,
    /// Optional dense vector column metadata (`n_comp * 4` `u64` entries: `[dim, vals_start, bits_start, bits_len]`).
    VecColMeta = 45,
    /// Optional flat unit-normalized `f32` dense vectors across all `CosineVector` comparisons.
    VecColValues = 46,
    /// Optional 1-bit validity bitsets (`u64`) for dense vectors across all `CosineVector` comparisons.
    VecColValidBits = 47,
}

impl SectionKind {
    const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::ModelSection),
            2 => Some(Self::TfDictSection),
            3 => Some(Self::BlockPassRanges),
            4 => Some(Self::BlockPostingKeys),
            5 => Some(Self::BlockFenceIndex),
            6 => Some(Self::BlockFenceRanges),
            7 => Some(Self::BlockPostingOff),
            8 => Some(Self::BlockPostingRecs),
            10 => Some(Self::RecordKeyBlob),
            11 => Some(Self::RecordKeyOff),
            12 => Some(Self::RecordKeyHashes),
            13 => Some(Self::RecordKeyIds),
            14 => Some(Self::RecordSourceIds),
            15 => Some(Self::NormColBlob),
            16 => Some(Self::NormColOff),
            20 => Some(Self::RecordToCluster),
            21 => Some(Self::ClusterOff),
            22 => Some(Self::ClusterMembers),
            23 => Some(Self::ClusterConfidence),
            30 => Some(Self::ColdAttrBlob),
            31 => Some(Self::ColdAttrOff),
            32 => Some(Self::SnmPassRanges),
            33 => Some(Self::SnmKeyBlob),
            34 => Some(Self::SnmKeyOff),
            35 => Some(Self::SnmRecs),
            40 => Some(Self::MetadataJson),
            41 => Some(Self::TfColMeta),
            42 => Some(Self::TfHashes),
            43 => Some(Self::TfCounts),
            44 => Some(Self::ClusterPersistentIds),
            45 => Some(Self::VecColMeta),
            46 => Some(Self::VecColValues),
            47 => Some(Self::VecColValidBits),
            _ => None,
        }
    }

    pub(crate) const fn is_optional(self) -> bool {
        matches!(
            self,
            Self::MetadataJson
                | Self::SnmPassRanges
                | Self::SnmKeyBlob
                | Self::SnmKeyOff
                | Self::SnmRecs
                | Self::TfColMeta
                | Self::TfHashes
                | Self::TfCounts
                | Self::ClusterPersistentIds
                | Self::VecColMeta
                | Self::VecColValues
                | Self::VecColValidBits
        )
    }
}

/// Embedded header + provenance metadata for an `RMATCH01` index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexProvenance {
    pub dataset: String,
    pub record_count: u32,
    pub cluster_count: u32,
    pub created_at: i64,
    pub mapped_bytes: usize,
    pub blocking_keys_total: usize,
    pub blocking_postings_total: usize,
    pub fence_entries_total: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ModelSectionPayload {
    pub(crate) model: ModelSpec,
    pub(crate) column_names: Vec<String>,
    pub(crate) source_names: Vec<String>,
}

/// Optional metadata JSON stored in `MetadataJson`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexMetadata {
    pub cluster_summary: ClusterSummary,
    pub blocking_stats: BlockingStats,
    /// 10-bin probability histogram `[0.0..0.1, ..., 0.9..1.0]` over non-vetoed scored pairs.
    #[serde(default)]
    pub score_histogram: [u64; 10],
    /// Count of pairs rejected by hard `cannot-link` vetoes.
    #[serde(default)]
    pub veto_count: u64,
    /// Next unused monotonic persistent entity ID for incremental delta runs.
    #[serde(default)]
    pub next_entity_id: Option<u64>,
}

/// Compute 10-bin probability histogram and veto count from batch scored pairs.
#[must_use]
pub fn compute_score_histogram(scored_pairs: &[ScoredPair]) -> ([u64; 10], u64) {
    let mut hist = [0u64; 10];
    let mut veto_count = 0u64;
    for p in scored_pairs {
        if p.vetoed {
            veto_count += 1;
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clamped probability * 10.0 is in [0.0, 9.99999] and fits in usize"
            )]
            #[expect(clippy::cast_sign_loss, reason = "probability is clamped to [0.0, 1.0]")]
            let bin = ((p.probability.clamp(0.0, 1.0) * 10.0).floor() as usize).min(9);
            hist[bin] += 1;
        }
    }
    (hist, veto_count)
}

/// Detailed view of a single indexed entity record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityRecordView {
    pub record_id: u32,
    pub record_key: String,
    pub source: String,
    pub cluster_id: u32,
    pub cluster_size: usize,
    pub cluster_confidence: f32,
    pub attributes: BTreeMap<String, String>,
}

/// Detailed view of a resolved cluster and all its member records.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterView {
    pub cluster_id: u32,
    pub size: usize,
    pub confidence: f32,
    pub members: Vec<EntityRecordView>,
}

/// One candidate hit returned by real-time `RmatchIndex::match_record`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchHit {
    pub record_id: u32,
    pub record_key: String,
    pub source: String,
    pub cluster_id: u32,
    pub cluster_size: usize,
    pub cluster_confidence: f32,
    pub match_weight: f64,
    pub match_probability: f64,
    pub decision: MatchDecision,
    pub attributes: BTreeMap<String, String>,
    pub explanation: MatchExplanation,
}

/// Response from real-time `RmatchIndex::match_record`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchResponse {
    pub candidates_evaluated: usize,
    pub hits: Vec<MatchHit>,
}

/// Zero-copy memory-mapped `RMATCH01` Entity Resolution index.
#[derive(Debug)]
pub struct RmatchIndex {
    pub provenance: IndexProvenance,
    pub model: ModelSpec,
    pub column_names: Vec<String>,
    pub source_names: Vec<String>,
    /// Legacy heap TF dictionary (empty when zero-copy POD `tf_col_meta`/`tf_hashes`/`tf_counts` are present).
    pub tf_table: TfTable,
    pub metadata: IndexMetadata,

    // Precompiled hot-loop scorer
    compiled_scorer: CompiledScorer,

    // Zero-copy POD TF dictionary (optional sections 41..43; `<1 ms` open at 1B rows)
    tf_col_meta: Region<u64>,
    tf_hashes: Region<u64>,
    tf_counts: Region<u32>,

    // BlockingIndex with 4 KiB page-fence table
    block_pass_ranges: Region<u64>,
    block_posting_keys: Region<u64>,
    block_fence_index: Region<u64>,
    block_fence_ranges: Region<u64>,
    block_posting_off: Region<u64>,
    block_posting_recs: Region<u32>,

    // CompactColumns
    key_blob: Region<u8>,
    key_off: Region<u64>,
    key_hashes: Region<u64>,
    key_ids: Region<u32>,
    source_ids: Region<u16>,
    norm_blob: Region<u8>,
    norm_off: Region<u64>,

    // EntityMap
    record_to_cluster: Region<u32>,
    cluster_off: Region<u32>,
    cluster_members: Region<u32>,
    cluster_confidence: Region<f32>,

    // ColdAttrs (demand-paged on read)
    cold_blob: Region<u8>,
    cold_off: Region<u64>,

    // Precomputed column/swap resolution maps initialized once at index open/build (zero per-query allocs)
    swap_comp_idx: Vec<Option<usize>>,
    swap_cold_idx: Vec<Option<usize>>,
    comp_cold_col_idx: Vec<Option<usize>>,

    // Optional true Sorted Neighborhood sorted-key range index
    snm_pass_ranges: Region<u64>,
    snm_key_blob: Region<u8>,
    snm_key_off: Region<u64>,
    snm_recs: Region<u32>,

    // Optional persistent monotonic entity IDs (section 44; empty when unused)
    cluster_persistent_ids: Region<u64>,

    // Optional dense vector columns (sections 45..47; empty when no CosineVector rules)
    vec_col_meta: Region<u64>,
    vec_col_values: Region<f32>,
    vec_col_valid_bits: Region<u64>,
}

struct QueryColMaps {
    swap_comp: Vec<Option<usize>>,
    swap_cold: Vec<Option<usize>>,
    comp_cold_col: Vec<Option<usize>>,
}

fn precompute_query_col_maps(model: &ModelSpec, column_names: &[String]) -> QueryColMaps {
    let swap_comp: Vec<Option<usize>> = model
        .comparisons
        .iter()
        .map(|r| {
            r.swap_column.as_ref().and_then(|sc| {
                model.comparisons.iter().position(|other| other.column == *sc && other.normalizer == r.normalizer)
            })
        })
        .collect();
    let swap_cold: Vec<Option<usize>> = model
        .comparisons
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if swap_comp[i].is_some() {
                None
            } else {
                r.swap_column.as_ref().and_then(|sc| column_names.iter().position(|c| c == sc))
            }
        })
        .collect();
    let comp_cold_col: Vec<Option<usize>> =
        model.comparisons.iter().map(|r| column_names.iter().position(|c| c == &r.column)).collect();
    QueryColMaps { swap_comp, swap_cold, comp_cold_col }
}

impl RmatchIndex {
    /// Build an in-memory [`RmatchIndex`] from a [`RecordTable`], trained [`ModelSpec`], and [`ClusterResult`].
    #[must_use]
    pub fn build(
        dataset: &str,
        table: &RecordTable,
        model: &ModelSpec,
        clusters: &ClusterResult,
        blocking_stats: BlockingStats,
    ) -> Self {
        let norm_cols = NormalizedColumns::build(table, model);
        let tf_table = TfTable::build(&norm_cols, model);
        Self::build_with_parts(dataset, table, model, &norm_cols, tf_table, clusters, blocking_stats, &[])
    }

    /// Build an [`RmatchIndex`] reusing pre-normalized columns, TF table, and scored-pair histogram telemetry.
    #[must_use]
    #[expect(clippy::too_many_arguments, reason = "public builder accepts precomputed resolution artifacts")]
    #[expect(clippy::too_many_lines, reason = "index builder packs all RMATCH01 sections sequentially")]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "RMATCH01 record/cluster/column counts and block offsets fit in u32/usize"
    )]
    pub fn build_with_parts(
        dataset: &str,
        table: &RecordTable,
        model: &ModelSpec,
        norm_cols: &NormalizedColumns,
        tf_table: TfTable,
        clusters: &ClusterResult,
        blocking_stats: BlockingStats,
        scored_pairs: &[ScoredPair],
    ) -> Self {
        let n = table.len();
        let c = clusters.cluster_count();
        let (score_histogram, veto_count) = compute_score_histogram(scored_pairs);

        // 1. Build BlockingIndex with 4 KiB page-fence table
        let raw_postings = extract_index_blocking_postings(table, &model.blocking);
        let mut block_pass_ranges = Vec::with_capacity(raw_postings.len() * 2);
        let mut block_posting_keys = Vec::new();
        let mut block_fence_index = Vec::new();
        let mut block_fence_ranges = Vec::with_capacity(raw_postings.len() * 2);
        let mut block_posting_off = vec![0u64];
        let mut block_posting_recs = Vec::new();

        for (_pass_id, postings) in raw_postings {
            let key_start = block_posting_keys.len() as u64;
            let fence_start = block_fence_index.len() as u64;

            let mut i = 0usize;
            while i < postings.len() {
                let key = postings[i].0;
                let mut j = i + 1;
                while j < postings.len() && postings[j].0 == key {
                    j += 1;
                }
                let local_key_idx = (block_posting_keys.len() as u64 - key_start) as usize;
                if local_key_idx.is_multiple_of(BLOCK_FENCE_STRIDE) {
                    block_fence_index.push(key);
                }
                block_posting_keys.push(key);
                for &(_, rid) in &postings[i..j] {
                    block_posting_recs.push(rid);
                }
                block_posting_off.push(block_posting_recs.len() as u64);
                i = j;
            }

            let key_end = block_posting_keys.len() as u64;
            let fence_end = block_fence_index.len() as u64;
            block_pass_ranges.push(key_start);
            block_pass_ranges.push(key_end);
            block_fence_ranges.push(fence_start);
            block_fence_ranges.push(fence_end);
        }

        // 1b. Build true Sorted Neighborhood sorted-key index for SNM rules (for online ±window range probes)
        let mut snm_pass_ranges = Vec::with_capacity(model.blocking.len() * 2);
        let mut snm_key_blob = Vec::new();
        let mut snm_key_off = vec![0u64];
        let mut snm_recs = Vec::new();
        for rule in &model.blocking {
            let start = snm_recs.len() as u64;
            if let BlockingRule::SortedNeighborhood { column, normalizer, max_block_size, stop_tokens, .. } = rule
                && let Some(ci) = table.column_index(column)
            {
                let mut items: Vec<(String, u32)> = Vec::with_capacity(n);
                for r in 0..n {
                    let norm = normalize_value_cow(table.get(RecordId(r as u32), ci), *normalizer);
                    let filtered = strip_stop_tokens(&norm, stop_tokens);
                    if !filtered.is_empty() {
                        items.push((filtered.into_owned(), r as u32));
                    }
                }
                items.sort_unstable();
                let mut i = 0usize;
                while i < items.len() {
                    let mut j = i + 1;
                    while j < items.len() && items[j].0 == items[i].0 {
                        j += 1;
                    }
                    if j - i <= *max_block_size {
                        for (k, rid) in &items[i..j] {
                            snm_key_blob.extend_from_slice(k.as_bytes());
                            snm_key_off.push(snm_key_blob.len() as u64);
                            snm_recs.push(*rid);
                        }
                    }
                    i = j;
                }
            }
            let end = snm_recs.len() as u64;
            snm_pass_ranges.push(start);
            snm_pass_ranges.push(end);
        }

        // 2. Build RecordKey lookup index
        let (rk_blob, rk_off) = table.record_keys_col().raw_parts();
        let mut key_pairs: Vec<(u64, u32)> =
            (0..n).map(|r| (fnv1a_64(table.record_key(RecordId(r as u32)).as_bytes()), r as u32)).collect();
        key_pairs.sort_unstable();
        let key_hashes: Vec<u64> = key_pairs.iter().map(|&(h, _)| h).collect();
        let key_ids: Vec<u32> = key_pairs.iter().map(|&(_, id)| id).collect();
        let source_ids: Vec<u16> = table.source_ids().iter().map(|s| s.0).collect();

        // 3. Pack NormCols (C_comp * N)
        let n_comp = model.comparisons.len();
        let mut norm_blob = Vec::new();
        let mut norm_off = Vec::with_capacity(n_comp * n + 1);
        norm_off.push(0u64);
        for c_idx in 0..n_comp {
            for r in 0..n {
                let s = norm_cols.get(c_idx, RecordId(r as u32));
                norm_blob.extend_from_slice(s.as_bytes());
                norm_off.push(norm_blob.len() as u64);
            }
        }

        // 4. Pack ColdAttrs (C_raw * N)
        let n_raw = table.column_names().len();
        let mut cold_blob = Vec::new();
        let mut cold_off = Vec::with_capacity(n_raw * n + 1);
        cold_off.push(0u64);
        for c_idx in 0..n_raw {
            for r in 0..n {
                let s = table.get(RecordId(r as u32), c_idx);
                cold_blob.extend_from_slice(s.as_bytes());
                cold_off.push(cold_blob.len() as u64);
            }
        }

        // 5. EntityMap
        let record_to_cluster: Vec<u32> = clusters.record_to_cluster.iter().map(|cid| cid.0).collect();
        let cluster_members: Vec<u32> = clusters.cluster_members.iter().map(|rid| rid.0).collect();

        // 5b. Pack zero-copy POD TF dictionary (pruned to count > 1, sorted per comparison)
        let (tf_col_meta, tf_hashes, tf_counts) = pack_pod_tf_table(&tf_table);
        let (vec_col_meta, vec_col_values, vec_col_valid_bits) = pack_vector_columns(&norm_cols.vector_cols);
        let compiled_scorer = CompiledScorer::compile(model);

        let created_at = now_unix();
        let provenance = IndexProvenance {
            dataset: dataset.to_string(),
            record_count: n as u32,
            cluster_count: c as u32,
            created_at,
            mapped_bytes: 0,
            blocking_keys_total: block_posting_keys.len(),
            blocking_postings_total: block_posting_recs.len(),
            fence_entries_total: block_fence_index.len(),
        };

        let column_names = table.column_names().to_vec();
        let QueryColMaps { swap_comp: swap_comp_idx, swap_cold: swap_cold_idx, comp_cold_col: comp_cold_col_idx } =
            precompute_query_col_maps(model, &column_names);

        Self {
            provenance,
            model: model.clone(),
            column_names,
            source_names: table.source_names().to_vec(),
            tf_table,
            metadata: IndexMetadata {
                cluster_summary: clusters.summary.clone(),
                blocking_stats,
                score_histogram,
                veto_count,
                next_entity_id: None,
            },
            compiled_scorer,
            tf_col_meta: Region::owned(tf_col_meta),
            tf_hashes: Region::owned(tf_hashes),
            tf_counts: Region::owned(tf_counts),
            block_pass_ranges: Region::owned(block_pass_ranges),
            block_posting_keys: Region::owned(block_posting_keys),
            block_fence_index: Region::owned(block_fence_index),
            block_fence_ranges: Region::owned(block_fence_ranges),
            block_posting_off: Region::owned(block_posting_off),
            block_posting_recs: Region::owned(block_posting_recs),
            key_blob: Region::owned(rk_blob.to_vec()),
            key_off: Region::owned(rk_off.to_vec()),
            key_hashes: Region::owned(key_hashes),
            key_ids: Region::owned(key_ids),
            source_ids: Region::owned(source_ids),
            norm_blob: Region::owned(norm_blob),
            norm_off: Region::owned(norm_off),
            record_to_cluster: Region::owned(record_to_cluster),
            cluster_off: Region::owned(clusters.cluster_off.clone()),
            cluster_members: Region::owned(cluster_members),
            cluster_confidence: Region::owned(clusters.cluster_confidence.clone()),
            cold_blob: Region::owned(cold_blob),
            cold_off: Region::owned(cold_off),
            swap_comp_idx,
            swap_cold_idx,
            comp_cold_col_idx,
            snm_pass_ranges: Region::owned(snm_pass_ranges),
            snm_key_blob: Region::owned(snm_key_blob),
            snm_key_off: Region::owned(snm_key_off),
            snm_recs: Region::owned(snm_recs),
            cluster_persistent_ids: Region::empty(),
            vec_col_meta: Region::owned(vec_col_meta),
            vec_col_values: Region::owned(vec_col_values),
            vec_col_valid_bits: Region::owned(vec_col_valid_bits),
        }
    }

    /// Return persistent monotonic entity IDs indexed by `ClusterId`, if recorded on this index.
    #[must_use]
    pub fn cluster_entity_ids(&self) -> Option<&[u64]> {
        if self.cluster_persistent_ids.is_empty() { None } else { Some(self.cluster_persistent_ids.as_slice()) }
    }

    /// Return the persistent entity ID for `cid` (falling back to `u64::from(cid.0)` when unset).
    #[must_use]
    #[inline]
    pub fn entity_id_for_cluster(&self, cid: ClusterId) -> u64 {
        self.cluster_persistent_ids.get(cid.as_usize()).copied().unwrap_or_else(|| u64::from(cid.0))
    }

    /// Return the next unused monotonic entity ID stored in metadata, if any.
    #[must_use]
    pub const fn next_entity_id(&self) -> Option<u64> {
        self.metadata.next_entity_id
    }

    /// Attach persistent monotonic entity IDs (from [`crate::delta::reconcile_clusters`]) onto this index
    /// so subsequent writes persist section `44` (`ClusterPersistentIds`) and `metadata.next_entity_id`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`] if `cluster_entity_ids.len() != self.cluster_count()`.
    pub fn set_persistent_entity_ids(&mut self, cluster_entity_ids: Vec<u64>, next_entity_id: u64) -> io::Result<()> {
        if cluster_entity_ids.len() != self.cluster_count() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "cluster_entity_ids length ({}) does not match cluster_count ({})",
                    cluster_entity_ids.len(),
                    self.cluster_count()
                ),
            ));
        }
        self.cluster_persistent_ids = Region::owned(cluster_entity_ids);
        self.metadata.next_entity_id = Some(next_entity_id);
        Ok(())
    }

    /// Serialize this index to an `RMATCH01` byte vector.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if metadata serialization fails or an I/O error if writing fails.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_to_writer(&mut out)?;
        Ok(out)
    }

    /// Write this index atomically to `path` via a unique sibling `.tmp` file + rename.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if creating, syncing, or atomically renaming the index file fails, or
    /// [`ErrorKind::InvalidData`] if metadata serialization fails.
    #[cfg(not(target_family = "wasm"))]
    pub fn write_to_path(&self, path: &Path) -> io::Result<u64> {
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.{}.{}.tmp",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("index"),
            std::process::id(),
            seq
        );
        let tmp_path = path.with_file_name(tmp_name);
        let write_res = (|| -> io::Result<u64> {
            let file = File::create(&tmp_path)?;
            let mut w = io::BufWriter::with_capacity(1 << 20, file);
            let n = self.write_to_writer(&mut w)?;
            w.flush()?;
            Ok(n)
        })();
        let written = match write_res {
            Ok(n) => n,
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
        };
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        Ok(written)
    }

    #[expect(clippy::too_many_lines, reason = "serializer writes RMATCH01 header, section directory, and payloads")]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "RMATCH01 header counts and section alignment padding fit in u32/usize"
    )]
    fn write_to_writer<W: Write>(&self, w: &mut W) -> io::Result<u64> {
        let model_payload = ModelSectionPayload {
            model: self.model.clone(),
            column_names: self.column_names.clone(),
            source_names: self.source_names.clone(),
        };
        let model_bytes = serde_json::to_vec(&model_payload).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        let (packed_meta, packed_hashes, packed_counts);
        let (tf_col_meta_slice, tf_hashes_slice, tf_counts_slice): (&[u64], &[u64], &[u32]) =
            if self.tf_col_meta.is_empty() && !self.tf_table.per_comparison.is_empty() {
                (packed_meta, packed_hashes, packed_counts) = pack_pod_tf_table(&self.tf_table);
                (&packed_meta, &packed_hashes, &packed_counts)
            } else {
                (&self.tf_col_meta, &self.tf_hashes, &self.tf_counts)
            };
        let tf_legacy_bytes = encode_empty_legacy_tf_header(tf_col_meta_slice, self.model.comparisons.len());
        let meta_bytes = serde_json::to_vec(&self.metadata).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;

        let mut sections: Vec<PendingSec<'_>> = vec![
            PendingSec::from_slice(SectionKind::ModelSection, &model_bytes),
            PendingSec::from_slice(SectionKind::TfDictSection, &tf_legacy_bytes),
            PendingSec::from_slice(SectionKind::BlockPassRanges, &self.block_pass_ranges),
            PendingSec::from_slice(SectionKind::BlockPostingKeys, &self.block_posting_keys),
            PendingSec::from_slice(SectionKind::BlockFenceIndex, &self.block_fence_index),
            PendingSec::from_slice(SectionKind::BlockFenceRanges, &self.block_fence_ranges),
            PendingSec::from_slice(SectionKind::BlockPostingOff, &self.block_posting_off),
            PendingSec::from_slice(SectionKind::BlockPostingRecs, &self.block_posting_recs),
            PendingSec::from_slice(SectionKind::RecordKeyBlob, &self.key_blob),
            PendingSec::from_slice(SectionKind::RecordKeyOff, &self.key_off),
            PendingSec::from_slice(SectionKind::RecordKeyHashes, &self.key_hashes),
            PendingSec::from_slice(SectionKind::RecordKeyIds, &self.key_ids),
            PendingSec::from_slice(SectionKind::RecordSourceIds, &self.source_ids),
            PendingSec::from_slice(SectionKind::NormColBlob, &self.norm_blob),
            PendingSec::from_slice(SectionKind::NormColOff, &self.norm_off),
            PendingSec::from_slice(SectionKind::RecordToCluster, &self.record_to_cluster),
            PendingSec::from_slice(SectionKind::ClusterOff, &self.cluster_off),
            PendingSec::from_slice(SectionKind::ClusterMembers, &self.cluster_members),
            PendingSec::from_slice(SectionKind::ClusterConfidence, &self.cluster_confidence),
            PendingSec::from_slice(SectionKind::ColdAttrBlob, &self.cold_blob),
            PendingSec::from_slice(SectionKind::ColdAttrOff, &self.cold_off),
            PendingSec::from_slice(SectionKind::SnmPassRanges, &self.snm_pass_ranges),
            PendingSec::from_slice(SectionKind::SnmKeyBlob, &self.snm_key_blob),
            PendingSec::from_slice(SectionKind::SnmKeyOff, &self.snm_key_off),
            PendingSec::from_slice(SectionKind::SnmRecs, &self.snm_recs),
            PendingSec::from_slice(SectionKind::MetadataJson, &meta_bytes),
            PendingSec::from_slice(SectionKind::TfColMeta, tf_col_meta_slice),
            PendingSec::from_slice(SectionKind::TfHashes, tf_hashes_slice),
            PendingSec::from_slice(SectionKind::TfCounts, tf_counts_slice),
        ];
        if !self.cluster_persistent_ids.is_empty() {
            sections.push(PendingSec::from_slice(SectionKind::ClusterPersistentIds, &self.cluster_persistent_ids));
        }
        if !self.vec_col_meta.is_empty() {
            sections.push(PendingSec::from_slice(SectionKind::VecColMeta, &self.vec_col_meta));
            sections.push(PendingSec::from_slice(SectionKind::VecColValues, &self.vec_col_values));
            sections.push(PendingSec::from_slice(SectionKind::VecColValidBits, &self.vec_col_valid_bits));
        }

        let dataset_bytes = self.provenance.dataset.as_bytes();
        let dataset_len_u32 = u32::try_from(dataset_bytes.len())
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "RMATCH01: dataset tag exceeds u32::MAX bytes"))?;
        let header_end = align_up((HEADER_FIXED_BYTES + dataset_bytes.len()) as u64, 8) as usize;
        let dir_end = header_end + sections.len() * DIR_ENTRY_BYTES;
        let meta_end = (dir_end + 8) as u64;

        let mut cursor = align_up(meta_end, SECTION_ALIGN);
        let mut entries = Vec::with_capacity(sections.len());
        for sec in &sections {
            let offset = cursor;
            let checksum = u64::from(crc32c(sec.bytes));
            let flags = if sec.kind.is_optional() { SECTION_OPTIONAL } else { 0 };
            entries.push(DirEntry {
                kind: sec.kind as u32,
                elem_size: sec.elem_size,
                offset,
                elem_len: sec.elem_len,
                checksum,
                flags,
            });
            cursor = align_up(offset + sec.bytes.len() as u64, SECTION_ALIGN);
        }

        let header_flags =
            COMPAT_FLAG_CHECKSUM_CRC32C | if tf_col_meta_slice.is_empty() { 0 } else { INCOMPAT_FLAG_POD_TF };
        let mut hdr = Vec::with_capacity(dir_end + 8);
        hdr.extend_from_slice(RMATCH_MAGIC);
        hdr.extend_from_slice(&RMATCH_FORMAT_VERSION.to_le_bytes());
        hdr.extend_from_slice(&header_flags.to_le_bytes());
        hdr.extend_from_slice(&self.provenance.record_count.to_le_bytes());
        hdr.extend_from_slice(&self.provenance.cluster_count.to_le_bytes());
        hdr.extend_from_slice(&self.provenance.created_at.to_le_bytes());
        hdr.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&dataset_len_u32.to_le_bytes());
        hdr.extend_from_slice(dataset_bytes);
        hdr.resize(header_end, 0);
        for e in &entries {
            hdr.extend_from_slice(&e.kind.to_le_bytes());
            hdr.extend_from_slice(&e.elem_size.to_le_bytes());
            hdr.extend_from_slice(&e.offset.to_le_bytes());
            hdr.extend_from_slice(&e.elem_len.to_le_bytes());
            hdr.extend_from_slice(&e.checksum.to_le_bytes());
            hdr.extend_from_slice(&e.flags.to_le_bytes());
        }
        let hdr_crc = u64::from(crc32c(&hdr));
        hdr.extend_from_slice(&hdr_crc.to_le_bytes());

        w.write_all(&hdr)?;
        let mut written = hdr.len() as u64;
        for (sec, e) in sections.iter().zip(&entries) {
            if e.offset > written {
                write_zeros(w, (e.offset - written) as usize)?;
                written = e.offset;
            }
            w.write_all(sec.bytes)?;
            written += sec.bytes.len() as u64;
        }
        if cursor > written {
            write_zeros(w, (cursor - written) as usize)?;
            written = cursor;
        }
        Ok(written)
    }

    /// Open an `RMATCH01` file via zero-copy `mmap` (`< 1 ms` open).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `path` cannot be opened or mapped, or [`ErrorKind::InvalidData`] if
    /// the file fails `RMATCH01` format or checksum verification.
    #[cfg(feature = "mmap")]
    pub fn open(path: &Path, verify: VerifyMode) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: `RMATCH01` files are immutable read-only snapshots written atomically via temp+rename.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::open_backing(&Backing::Mmap(Arc::new(mmap)), verify)
    }

    /// Open an `RMATCH01` index from an in-memory byte slice (used by WASM, FFI bytes, and tests).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if `bytes` is not a valid `RMATCH01` payload or fails
    /// the requested [`VerifyMode`].
    pub fn open_bytes(bytes: &[u8], verify: VerifyMode) -> io::Result<Self> {
        Self::open_backing(&Backing::Slice(bytes), verify)
    }

    /// Open an `RMATCH01` index zero-copy from a shared `Arc<[u8]>` buffer (zero heap section copies).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if `buf` is not a valid `RMATCH01` payload or fails
    /// the requested [`VerifyMode`].
    pub fn open_shared(buf: Arc<[u8]>, verify: VerifyMode) -> io::Result<Self> {
        Self::open_backing(&Backing::Shared(buf), verify)
    }

    /// Prefault all hot index sections into RAM (`MADV_WILLNEED` + page touch).
    pub fn warm(&self) {
        self.block_pass_ranges.advise_willneed();
        self.block_fence_index.advise_willneed();
        self.block_fence_ranges.advise_willneed();
        self.block_posting_keys.advise_willneed();
        self.block_posting_off.advise_willneed();
        self.block_posting_recs.advise_willneed();
        self.tf_col_meta.advise_willneed();
        self.tf_hashes.advise_willneed();
        self.tf_counts.advise_willneed();
        self.record_to_cluster.advise_willneed();
        self.cluster_off.advise_willneed();
        self.norm_off.advise_willneed();
        self.norm_blob.advise_willneed();
        let _ = self.block_fence_index.prefault()
            ^ self.block_posting_keys.prefault()
            ^ self.record_to_cluster.prefault()
            ^ self.tf_hashes.prefault()
            ^ self.norm_off.prefault();
    }

    /// Hybrid NVMe-friendly warmup for 100M–1B+ row indices:
    /// advises `MADV_RANDOM` on large cold/demand-paged arrays and prefaults ONLY tiny hot
    /// metadata/fence tables (`BlockPassRanges`, `BlockFenceIndex`, `BlockFenceRanges`, `TfColMeta`) so RAM
    /// stays minimal while lookups incur `<= 1` page fault.
    pub fn warm_hybrid(&self) {
        self.block_posting_keys.advise_random();
        self.block_posting_off.advise_random();
        self.block_posting_recs.advise_random();
        self.key_blob.advise_random();
        self.key_off.advise_random();
        self.key_hashes.advise_random();
        self.key_ids.advise_random();
        self.norm_blob.advise_random();
        self.norm_off.advise_random();
        self.cold_blob.advise_random();
        self.cold_off.advise_random();
        self.snm_key_blob.advise_random();
        self.snm_key_off.advise_random();
        self.snm_recs.advise_random();
        self.tf_hashes.advise_random();
        self.tf_counts.advise_random();
        self.cluster_members.advise_random();

        self.block_pass_ranges.advise_willneed();
        self.block_fence_index.advise_willneed();
        self.block_fence_ranges.advise_willneed();
        self.tf_col_meta.advise_willneed();
        let _ = self.block_pass_ranges.prefault()
            ^ self.block_fence_index.prefault()
            ^ self.block_fence_ranges.prefault()
            ^ self.tf_col_meta.prefault();
    }

    /// Return a zero-copy [`TfColRef`] for comparison `comp_idx` (uses POD mmap sections when present,
    /// falling back to legacy heap `TfTable` for older `RMATCH01` files).
    #[must_use]
    #[inline]
    pub fn tf_col(&self, comp_idx: usize) -> Option<TfColRef<'_>> {
        if let Some(meta_end) = comp_idx.checked_add(1).and_then(|v| v.checked_mul(3))
            && self.tf_col_meta.len() >= meta_end
        {
            let base = meta_end - 3;
            let total_non_null = self.tf_col_meta[base];
            let start = usize::try_from(self.tf_col_meta[base + 1]).ok()?;
            let end = usize::try_from(self.tf_col_meta[base + 2]).ok()?;
            if start <= end && end <= self.tf_hashes.len() && end <= self.tf_counts.len() {
                return Some(TfColRef::Pod {
                    total_non_null,
                    hashes: &self.tf_hashes[start..end],
                    counts: &self.tf_counts[start..end],
                });
            }
        }
        self.tf_table.per_comparison.get(comp_idx).map(TfColRef::Map)
    }

    /// Return zero-copy [`TfColRef`] views parallel to `self.model.comparisons`.
    #[must_use]
    pub fn tf_col_refs(&self) -> Vec<Option<TfColRef<'_>>> {
        (0..self.model.comparisons.len()).map(|i| self.tf_col(i)).collect()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "RMATCH01 loader validates header, directory, sections, and structural bounds"
    )]
    fn open_backing(backing: &Backing<'_>, verify: VerifyMode) -> io::Result<Self> {
        let raw = backing.as_bytes();
        let bad = |msg: &str| io::Error::new(ErrorKind::InvalidData, format!("RMATCH01: {msg}"));
        if raw.len() < HEADER_FIXED_BYTES + 8 {
            return Err(bad("file truncated"));
        }
        if &raw[0..8] != RMATCH_MAGIC {
            return Err(bad("invalid magic (expected RMATCH01)"));
        }
        let version = read_u32_le(raw, 8).ok_or_else(|| bad("truncated header"))?;
        if version != RMATCH_FORMAT_VERSION {
            return Err(io::Error::new(ErrorKind::InvalidData, format!("RMATCH01: unsupported version {version}")));
        }
        let flags = read_u32_le(raw, 12).ok_or_else(|| bad("truncated header"))?;
        let incompat = flags & 0x0000_FFFF;
        if (incompat & !INCOMPAT_FLAG_POD_TF) != 0 {
            return Err(bad("unknown incompatible header flags"));
        }
        let require_pod_tf = (incompat & INCOMPAT_FLAG_POD_TF) != 0;
        let record_count = read_u32_le(raw, 16).ok_or_else(|| bad("truncated header"))?;
        let cluster_count = read_u32_le(raw, 20).ok_or_else(|| bad("truncated header"))?;
        let created_at = read_i64_le(raw, 24).ok_or_else(|| bad("truncated header"))?;
        let section_count_u32 = read_u32_le(raw, 32).ok_or_else(|| bad("truncated header"))?;
        let dataset_len_u32 = read_u32_le(raw, 36).ok_or_else(|| bad("truncated header"))?;
        let section_count =
            usize::try_from(section_count_u32).map_err(|_| bad("section_count exceeds addressable memory"))?;

        if section_count > MAX_SECTION_COUNT {
            return Err(bad("section_count exceeds limit"));
        }
        let dataset_end_u64 = (HEADER_FIXED_BYTES as u64)
            .checked_add(u64::from(dataset_len_u32))
            .ok_or_else(|| bad("dataset_len overflow"))?;
        let header_end_u64 = checked_align_up(dataset_end_u64, 8).ok_or_else(|| bad("header alignment overflow"))?;
        let dir_bytes_u64 = u64::from(section_count_u32)
            .checked_mul(DIR_ENTRY_BYTES as u64)
            .ok_or_else(|| bad("directory size overflow"))?;
        let dir_end_u64 = header_end_u64.checked_add(dir_bytes_u64).ok_or_else(|| bad("directory offset overflow"))?;
        let meta_end_u64 = dir_end_u64.checked_add(8).ok_or_else(|| bad("header checksum offset overflow"))?;

        let dataset_end =
            usize::try_from(dataset_end_u64).map_err(|_| bad("dataset_len exceeds addressable memory"))?;
        let header_end = usize::try_from(header_end_u64).map_err(|_| bad("header_end exceeds addressable memory"))?;
        let dir_end = usize::try_from(dir_end_u64).map_err(|_| bad("dir_end exceeds addressable memory"))?;
        let meta_end = usize::try_from(meta_end_u64).map_err(|_| bad("header exceeds addressable memory"))?;
        if meta_end > raw.len() {
            return Err(bad("truncated header/directory"));
        }
        let stored_hdr_crc = read_u64_le(raw, dir_end).ok_or_else(|| bad("truncated header checksum"))?;
        let actual_hdr_crc = u64::from(crc32c(&raw[0..dir_end]));
        if stored_hdr_crc != actual_hdr_crc {
            return Err(bad("header/directory CRC32C mismatch"));
        }

        let dataset = std::str::from_utf8(&raw[HEADER_FIXED_BYTES..dataset_end])
            .map_err(|_| bad("invalid UTF-8 dataset tag"))?
            .to_string();

        let mut dir_map: HashMap<u32, DirEntry> = HashMap::with_capacity(section_count);
        for i in 0..section_count {
            let off = header_end + i * DIR_ENTRY_BYTES;
            let e = DirEntry {
                kind: read_u32_le(raw, off).ok_or_else(|| bad("truncated directory entry"))?,
                elem_size: read_u32_le(raw, off + 4).ok_or_else(|| bad("truncated directory entry"))?,
                offset: read_u64_le(raw, off + 8).ok_or_else(|| bad("truncated directory entry"))?,
                elem_len: read_u64_le(raw, off + 16).ok_or_else(|| bad("truncated directory entry"))?,
                checksum: read_u64_le(raw, off + 24).ok_or_else(|| bad("truncated directory entry"))?,
                flags: read_u64_le(raw, off + 32).ok_or_else(|| bad("truncated directory entry"))?,
            };
            let byte_len =
                e.elem_len.checked_mul(u64::from(e.elem_size)).ok_or_else(|| bad("section byte_len overflow"))?;
            let end = e.offset.checked_add(byte_len).ok_or_else(|| bad("section offset overflow"))?;
            let start_usize =
                usize::try_from(e.offset).map_err(|_| bad("section offset exceeds addressable memory"))?;
            let end_usize = usize::try_from(end).map_err(|_| bad("section end exceeds addressable memory"))?;
            if end_usize > raw.len() {
                return Err(bad("section extends past EOF"));
            }
            if verify == VerifyMode::Full {
                let sec_bytes = &raw[start_usize..end_usize];
                let got = u64::from(crc32c(sec_bytes));
                if got != e.checksum {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        format!("RMATCH01: CRC32C mismatch in section kind {}", e.kind),
                    ));
                }
            }
            if SectionKind::from_u32(e.kind).is_none() && (e.flags & SECTION_OPTIONAL) == 0 {
                return Err(bad("unknown required section kind"));
            }
            if dir_map.insert(e.kind, e).is_some() {
                return Err(bad("duplicate section kind in directory"));
            }
        }

        let slice_of = |k: SectionKind| -> io::Result<&[u8]> {
            let e = dir_map.get(&(k as u32)).ok_or_else(|| bad("missing required section"))?;
            let start = usize::try_from(e.offset).map_err(|_| bad("section offset overflow"))?;
            let byte_len = usize::try_from(
                e.elem_len.checked_mul(u64::from(e.elem_size)).ok_or_else(|| bad("section byte_len overflow"))?,
            )
            .map_err(|_| bad("section byte_len overflow"))?;
            Ok(&raw[start..start + byte_len])
        };

        let region_of = |k: SectionKind| -> io::Result<DirEntry> {
            dir_map.get(&(k as u32)).copied().ok_or_else(|| bad("missing required section"))
        };

        let model_payload: ModelSectionPayload = serde_json::from_slice(slice_of(SectionKind::ModelSection)?)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("RMATCH01 ModelSection: {e}")))?;
        model_payload.model.validate()?;

        let (tf_col_meta, tf_hashes, tf_counts, tf_table) = if let (Some(&e_meta), Some(&e_h), Some(&e_c)) = (
            dir_map.get(&(SectionKind::TfColMeta as u32)),
            dir_map.get(&(SectionKind::TfHashes as u32)),
            dir_map.get(&(SectionKind::TfCounts as u32)),
        ) {
            // Zero-copy mmap POD TF dictionary: ZERO heap FastMap deserialization (`<1 ms` open at 1B rows)!
            (
                backing.region::<u64>(e_meta)?,
                backing.region::<u64>(e_h)?,
                backing.region::<u32>(e_c)?,
                TfTable::default(),
            )
        } else if require_pod_tf {
            return Err(bad("INCOMPAT_FLAG_POD_TF set but POD TF sections 41-43 are missing"));
        } else {
            let legacy = TfTable::from_bytes(slice_of(SectionKind::TfDictSection)?)?;
            (Region::empty(), Region::empty(), Region::empty(), legacy)
        };
        let metadata = if let Some(e) = dir_map.get(&(SectionKind::MetadataJson as u32)) {
            let start = usize::try_from(e.offset).map_err(|_| bad("metadata offset overflow"))?;
            let len = usize::try_from(
                e.elem_len.checked_mul(u64::from(e.elem_size)).ok_or_else(|| bad("metadata byte_len overflow"))?,
            )
            .map_err(|_| bad("metadata byte_len overflow"))?;
            serde_json::from_slice(&raw[start..start + len]).unwrap_or_default()
        } else {
            IndexMetadata::default()
        };

        let block_pass_ranges = backing.region::<u64>(region_of(SectionKind::BlockPassRanges)?)?;
        let block_posting_keys = backing.region::<u64>(region_of(SectionKind::BlockPostingKeys)?)?;
        let block_fence_index = backing.region::<u64>(region_of(SectionKind::BlockFenceIndex)?)?;
        let block_fence_ranges = backing.region::<u64>(region_of(SectionKind::BlockFenceRanges)?)?;
        let block_posting_off = backing.region::<u64>(region_of(SectionKind::BlockPostingOff)?)?;
        let block_posting_recs = backing.region::<u32>(region_of(SectionKind::BlockPostingRecs)?)?;
        let key_blob = backing.region::<u8>(region_of(SectionKind::RecordKeyBlob)?)?;
        let key_off = backing.region::<u64>(region_of(SectionKind::RecordKeyOff)?)?;
        let key_hashes = backing.region::<u64>(region_of(SectionKind::RecordKeyHashes)?)?;
        let key_ids = backing.region::<u32>(region_of(SectionKind::RecordKeyIds)?)?;
        let source_ids = backing.region::<u16>(region_of(SectionKind::RecordSourceIds)?)?;
        let norm_blob = backing.region::<u8>(region_of(SectionKind::NormColBlob)?)?;
        let norm_off = backing.region::<u64>(region_of(SectionKind::NormColOff)?)?;
        let record_to_cluster = backing.region::<u32>(region_of(SectionKind::RecordToCluster)?)?;
        let cluster_off = backing.region::<u32>(region_of(SectionKind::ClusterOff)?)?;
        let cluster_members = backing.region::<u32>(region_of(SectionKind::ClusterMembers)?)?;
        let cluster_confidence = backing.region::<f32>(region_of(SectionKind::ClusterConfidence)?)?;
        let cold_blob = backing.region::<u8>(region_of(SectionKind::ColdAttrBlob)?)?;
        let cold_off = backing.region::<u64>(region_of(SectionKind::ColdAttrOff)?)?;

        let (snm_pass_ranges, snm_key_blob, snm_key_off, snm_recs) =
            if let (Some(&e_pr), Some(&e_kb), Some(&e_ko), Some(&e_rc)) = (
                dir_map.get(&(SectionKind::SnmPassRanges as u32)),
                dir_map.get(&(SectionKind::SnmKeyBlob as u32)),
                dir_map.get(&(SectionKind::SnmKeyOff as u32)),
                dir_map.get(&(SectionKind::SnmRecs as u32)),
            ) {
                (
                    backing.region::<u64>(e_pr)?,
                    backing.region::<u8>(e_kb)?,
                    backing.region::<u64>(e_ko)?,
                    backing.region::<u32>(e_rc)?,
                )
            } else {
                (Region::empty(), Region::empty(), Region::owned(vec![0u64]), Region::empty())
            };

        let cluster_persistent_ids = if let Some(&e_pid) = dir_map.get(&(SectionKind::ClusterPersistentIds as u32)) {
            backing.region::<u64>(e_pid)?
        } else {
            Region::empty()
        };
        let (vec_col_meta, vec_col_values, vec_col_valid_bits) = if let (Some(&e_vm), Some(&e_vv), Some(&e_vb)) = (
            dir_map.get(&(SectionKind::VecColMeta as u32)),
            dir_map.get(&(SectionKind::VecColValues as u32)),
            dir_map.get(&(SectionKind::VecColValidBits as u32)),
        ) {
            (backing.region::<u64>(e_vm)?, backing.region::<f32>(e_vv)?, backing.region::<u64>(e_vb)?)
        } else {
            (Region::empty(), Region::empty(), Region::empty())
        };

        let n = usize::try_from(record_count).map_err(|_| bad("record_count exceeds addressable memory"))?;
        let c = usize::try_from(cluster_count).map_err(|_| bad("cluster_count exceeds addressable memory"))?;
        let n_plus_1 = n.checked_add(1).ok_or_else(|| bad("record_count + 1 overflow"))?;
        let c_plus_1 = c.checked_add(1).ok_or_else(|| bad("cluster_count + 1 overflow"))?;
        let n_passes = model_payload.model.blocking.len();
        let n_passes_x2 = n_passes.checked_mul(2).ok_or_else(|| bad("blocking pass count overflow"))?;
        let n_comp = model_payload.model.comparisons.len();
        let n_comp_x3 = n_comp.checked_mul(3).ok_or_else(|| bad("comparison count overflow"))?;
        let n_raw_cols = model_payload.column_names.len();
        let norm_slots = n_comp.checked_mul(n).ok_or_else(|| bad("norm slots overflow"))?;
        let norm_slots_plus_1 = norm_slots.checked_add(1).ok_or_else(|| bad("norm slots + 1 overflow"))?;
        let cold_slots = n_raw_cols.checked_mul(n).ok_or_else(|| bad("cold slots overflow"))?;
        let cold_slots_plus_1 = cold_slots.checked_add(1).ok_or_else(|| bad("cold slots + 1 overflow"))?;
        let block_posting_off_len =
            block_posting_keys.len().checked_add(1).ok_or_else(|| bad("block_posting_keys + 1 overflow"))?;
        let snm_key_off_len = snm_recs.len().checked_add(1).ok_or_else(|| bad("snm_recs + 1 overflow"))?;

        let has_pod_tf = !tf_col_meta.is_empty();
        if record_to_cluster.len() != n
            || cluster_off.len() != c_plus_1
            || cluster_members.len() != n
            || cluster_confidence.len() != c
            || key_off.len() != n_plus_1
            || key_hashes.len() != n
            || key_ids.len() != n
            || source_ids.len() != n
            || norm_off.len() != norm_slots_plus_1
            || cold_off.len() != cold_slots_plus_1
            || block_pass_ranges.len() != n_passes_x2
            || block_fence_ranges.len() != n_passes_x2
            || block_posting_off.len() != block_posting_off_len
            || (has_pod_tf && (tf_col_meta.len() != n_comp_x3 || tf_hashes.len() != tf_counts.len()))
            || (!has_pod_tf && tf_table.per_comparison.len() != n_comp)
            || (!snm_pass_ranges.is_empty() && snm_pass_ranges.len() != n_passes_x2)
            || snm_key_off.len() != snm_key_off_len
            || (!cluster_persistent_ids.is_empty() && cluster_persistent_ids.len() != c)
            || (!vec_col_meta.is_empty() && vec_col_meta.len() != n_comp.saturating_mul(4))
        {
            return Err(bad("structural length mismatch"));
        }

        if verify != VerifyMode::HeaderOnly {
            validate_offsets_u64(&key_off, key_blob.len() as u64, "key_off")?;
            validate_offsets_u64(&norm_off, norm_blob.len() as u64, "norm_off")?;
            validate_offsets_u64(&cold_off, cold_blob.len() as u64, "cold_off")?;
            validate_offsets_u64(&block_posting_off, block_posting_recs.len() as u64, "block_posting_off")?;
            validate_offsets_u64(&snm_key_off, snm_key_blob.len() as u64, "snm_key_off")?;
            validate_offsets_u32(&cluster_off, record_count, "cluster_off")?;
            if cluster_off[c] as usize != n {
                return Err(bad("cluster_off final offset != record_count"));
            }
            for &cid in record_to_cluster.as_slice() {
                if (cid as usize) >= c {
                    return Err(bad("record_to_cluster out of range"));
                }
            }
            for &rid in cluster_members.as_slice() {
                if (rid as usize) >= n {
                    return Err(bad("cluster_members out of range"));
                }
            }
            for &rid in key_ids.as_slice() {
                if (rid as usize) >= n {
                    return Err(bad("key_ids out of range"));
                }
            }
            for &rid in block_posting_recs.as_slice() {
                if (rid as usize) >= n {
                    return Err(bad("block_posting_recs out of range"));
                }
            }
            for &rid in snm_recs.as_slice() {
                if (rid as usize) >= n {
                    return Err(bad("snm_recs out of range"));
                }
            }
            for p in 0..n_passes {
                let ks = block_pass_ranges[p * 2];
                let ke = block_pass_ranges[p * 2 + 1];
                if ks > ke || !usize::try_from(ke).is_ok_and(|v| v <= block_posting_keys.len()) {
                    return Err(bad("block_pass_ranges out of range"));
                }
                let fs = block_fence_ranges[p * 2];
                let fe = block_fence_ranges[p * 2 + 1];
                if fs > fe || !usize::try_from(fe).is_ok_and(|v| v <= block_fence_index.len()) {
                    return Err(bad("block_fence_ranges out of range"));
                }
                let expected_fences = (ke - ks).div_ceil(BLOCK_FENCE_STRIDE as u64);
                if fe - fs != expected_fences {
                    return Err(bad("block_fence_ranges length mismatch"));
                }
                if !snm_pass_ranges.is_empty() {
                    let ss = snm_pass_ranges[p * 2];
                    let se = snm_pass_ranges[p * 2 + 1];
                    if ss > se || !usize::try_from(se).is_ok_and(|v| v <= snm_recs.len()) {
                        return Err(bad("snm_pass_ranges out of range"));
                    }
                }
            }
            if has_pod_tf {
                for comp in 0..n_comp {
                    let s = tf_col_meta[comp * 3 + 1];
                    let e = tf_col_meta[comp * 3 + 2];
                    if s > e || !usize::try_from(e).is_ok_and(|v| v <= tf_hashes.len()) {
                        return Err(bad("tf_col_meta range out of bounds"));
                    }
                }
            }
        }

        let compiled_scorer = CompiledScorer::compile(&model_payload.model);
        let provenance = IndexProvenance {
            dataset,
            record_count,
            cluster_count,
            created_at,
            mapped_bytes: raw.len(),
            blocking_keys_total: block_posting_keys.len(),
            blocking_postings_total: block_posting_recs.len(),
            fence_entries_total: block_fence_index.len(),
        };

        let QueryColMaps { swap_comp: swap_comp_idx, swap_cold: swap_cold_idx, comp_cold_col: comp_cold_col_idx } =
            precompute_query_col_maps(&model_payload.model, &model_payload.column_names);

        Ok(Self {
            provenance,
            model: model_payload.model,
            column_names: model_payload.column_names,
            source_names: model_payload.source_names,
            tf_table,
            metadata,
            compiled_scorer,
            tf_col_meta,
            tf_hashes,
            tf_counts,
            block_pass_ranges,
            block_posting_keys,
            block_fence_index,
            block_fence_ranges,
            block_posting_off,
            block_posting_recs,
            key_blob,
            key_off,
            key_hashes,
            key_ids,
            source_ids,
            norm_blob,
            norm_off,
            record_to_cluster,
            cluster_off,
            cluster_members,
            cluster_confidence,
            cold_blob,
            cold_off,
            swap_comp_idx,
            swap_cold_idx,
            comp_cold_col_idx,
            snm_pass_ranges,
            snm_key_blob,
            snm_key_off,
            snm_recs,
            cluster_persistent_ids,
            vec_col_meta,
            vec_col_values,
            vec_col_valid_bits,
        })
    }

    #[must_use]
    #[inline]
    pub fn record_count(&self) -> usize {
        self.provenance.record_count as usize
    }

    #[must_use]
    #[inline]
    pub fn cluster_count(&self) -> usize {
        self.provenance.cluster_count as usize
    }

    #[must_use]
    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "mapped key_blob offsets fit within addressable usize")]
    pub fn record_key(&self, rec: RecordId) -> &str {
        let i = rec.as_usize();
        let s = self.key_off[i] as usize;
        let e = self.key_off[i + 1] as usize;
        std::str::from_utf8(&self.key_blob[s..e]).unwrap_or("")
    }

    #[must_use]
    #[inline]
    pub fn record_source(&self, rec: RecordId) -> &str {
        let sid = self.source_ids[rec.as_usize()] as usize;
        self.source_names.get(sid).map_or("default", String::as_str)
    }

    #[must_use]
    #[inline]
    pub fn norm_value(&self, comp_idx: usize, rec: RecordId) -> &str {
        let Some(slot) = comp_idx.checked_mul(self.record_count()).and_then(|base| base.checked_add(rec.as_usize()))
        else {
            return "";
        };
        let Some(next_slot) = slot.checked_add(1) else {
            return "";
        };
        let (Some(&s), Some(&e)) = (self.norm_off.get(slot), self.norm_off.get(next_slot)) else {
            return "";
        };
        let (Ok(s), Ok(e)) = (usize::try_from(s), usize::try_from(e)) else {
            return "";
        };
        self.norm_blob.get(s..e).and_then(|bytes| std::str::from_utf8(bytes).ok()).unwrap_or("")
    }

    #[must_use]
    #[inline]
    pub fn cold_value(&self, col_idx: usize, rec: RecordId) -> &str {
        let Some(slot) = col_idx.checked_mul(self.record_count()).and_then(|base| base.checked_add(rec.as_usize()))
        else {
            return "";
        };
        let Some(next_slot) = slot.checked_add(1) else {
            return "";
        };
        let (Some(&s), Some(&e)) = (self.cold_off.get(slot), self.cold_off.get(next_slot)) else {
            return "";
        };
        let (Ok(s), Ok(e)) = (usize::try_from(s), usize::try_from(e)) else {
            return "";
        };
        self.cold_blob.get(s..e).and_then(|bytes| std::str::from_utf8(bytes).ok()).unwrap_or("")
    }

    /// Resolve an external record key string (or numeric `RecordId`) to a [`RecordId`] in `O(log N)`.
    #[must_use]
    pub fn resolve_key(&self, id_or_key: &str) -> Option<RecordId> {
        let h = fnv1a_64(id_or_key.as_bytes());
        let pos = self.key_hashes.partition_point(|&x| x < h);
        let mut idx = pos;
        while idx < self.key_hashes.len() && self.key_hashes[idx] == h {
            let rid = RecordId(self.key_ids[idx]);
            if self.record_key(rid) == id_or_key {
                return Some(rid);
            }
            idx += 1;
        }
        if let Ok(num) = id_or_key.parse::<u32>()
            && (num as usize) < self.record_count()
        {
            return Some(RecordId(num));
        }
        None
    }

    /// Resolve an exact `(source_name, record_key)` pair to a [`RecordId`] in `O(log N)` with no
    /// numeric `RecordId` fallback. When `source_name` is empty, matches the first record with
    /// exact `record_key`.
    #[must_use]
    pub fn resolve_source_key(&self, source_name: &str, record_key: &str) -> Option<RecordId> {
        if record_key.is_empty() {
            return None;
        }
        let h = fnv1a_64(record_key.as_bytes());
        let pos = self.key_hashes.partition_point(|&x| x < h);
        let mut idx = pos;
        while idx < self.key_hashes.len() && self.key_hashes[idx] == h {
            let rid = RecordId(self.key_ids[idx]);
            if self.record_key(rid) == record_key && (source_name.is_empty() || self.record_source(rid) == source_name)
            {
                return Some(rid);
            }
            idx += 1;
        }
        None
    }

    /// Return `(cluster_id, cluster_size)` for `rec` directly from mapped `EntityMap` regions
    /// with zero heap allocations and zero `ColdAttrs` page faults.
    #[must_use]
    #[inline]
    pub fn record_cluster_info(&self, rec: RecordId) -> Option<(u32, u32)> {
        let cid = *self.record_to_cluster.get(rec.as_usize())?;
        let cid_usize = cid as usize;
        let start = *self.cluster_off.get(cid_usize)?;
        let end = *self.cluster_off.get(cid_usize.checked_add(1)?)?;
        Some((cid, end.saturating_sub(start)))
    }

    /// Probe `BlockingIndex` for pass `pass_idx` and key `hash` using the 4 KiB page-fence table (`<= 1` I/O page).
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "mapped blocking index offsets fit within addressable usize")]
    pub fn probe_blocking_pass(&self, pass_idx: usize, key_hash: u64) -> &[u32] {
        let Some(base) = pass_idx.checked_mul(2) else {
            return &[];
        };
        let Some(end_idx) = base.checked_add(1) else {
            return &[];
        };
        if end_idx >= self.block_pass_ranges.len() || end_idx >= self.block_fence_ranges.len() {
            return &[];
        }
        let k_start = self.block_pass_ranges[base] as usize;
        let k_end = self.block_pass_ranges[end_idx] as usize;
        if k_start >= k_end {
            return &[];
        }
        let keys = &self.block_posting_keys[k_start..k_end];

        // Narrow to a single 512-entry (4 KiB) page using the fence index!
        let f_start = self.block_fence_ranges[base] as usize;
        let f_end = self.block_fence_ranges[end_idx] as usize;
        let (lo, hi) = if f_start < f_end {
            let fences = &self.block_fence_index[f_start..f_end];
            let p = fences.partition_point(|&fv| fv <= key_hash);
            if p == 0 {
                return &[];
            }
            let page = p - 1;
            let lo = page.saturating_mul(BLOCK_FENCE_STRIDE);
            let hi = (page.saturating_add(1).saturating_mul(BLOCK_FENCE_STRIDE)).min(keys.len());
            if lo >= hi {
                return &[];
            }
            (lo, hi)
        } else {
            (0, keys.len())
        };

        if let Ok(rel) = keys[lo..hi].binary_search(&key_hash) {
            let abs_key = k_start + lo + rel;
            let r_start = self.block_posting_off[abs_key] as usize;
            let r_end = self.block_posting_off[abs_key + 1] as usize;
            &self.block_posting_recs[r_start..r_end]
        } else {
            &[]
        }
    }

    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "mapped SNM key blob offsets fit within addressable usize")]
    fn snm_key(&self, entry_idx: usize) -> &str {
        let s = self.snm_key_off[entry_idx] as usize;
        let e = self.snm_key_off[entry_idx + 1] as usize;
        std::str::from_utf8(&self.snm_key_blob[s..e]).unwrap_or("")
    }

    /// Probe a `SortedNeighborhood` pass using binary search over sorted normalized keys (`±window`).
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "mapped SNM pass range offsets fit within addressable usize")]
    pub fn probe_snm_pass(&self, pass_idx: usize, normalized_query: &str, window: usize) -> &[u32] {
        if normalized_query.is_empty() {
            return &[];
        }
        let Some(base) = pass_idx.checked_mul(2) else {
            return &[];
        };
        let Some(end_idx) = base.checked_add(1) else {
            return &[];
        };
        if end_idx >= self.snm_pass_ranges.len() {
            return &[];
        }
        let start = self.snm_pass_ranges[base] as usize;
        let end = self.snm_pass_ranges[end_idx] as usize;
        if start >= end {
            return &[];
        }
        let len = end - start;
        // Lower bound: first index with key >= normalized_query
        let mut lo_eq = 0usize;
        let mut hi = len;
        while lo_eq < hi {
            let mid = lo_eq + (hi - lo_eq) / 2;
            if self.snm_key(start + mid) < normalized_query {
                lo_eq = mid + 1;
            } else {
                hi = mid;
            }
        }
        // Upper bound: first index with key > normalized_query (spans any identical-key run)
        let mut hi_eq = lo_eq;
        let mut hi2 = len;
        while hi_eq < hi2 {
            let mid = hi_eq + (hi2 - hi_eq) / 2;
            if self.snm_key(start + mid) <= normalized_query {
                hi_eq = mid + 1;
            } else {
                hi2 = mid;
            }
        }
        let win_lo = lo_eq.saturating_sub(window);
        let win_hi = hi_eq.saturating_add(window).min(len);
        &self.snm_recs[start + win_lo..start + win_hi]
    }

    /// Demand-page all cold display attributes for one record.
    #[must_use]
    pub fn record_attributes(&self, rec: RecordId) -> BTreeMap<String, String> {
        let mut attrs = BTreeMap::new();
        for (col_idx, col_name) in self.column_names.iter().enumerate() {
            let v = self.cold_value(col_idx, rec);
            if !v.is_empty() {
                attrs.insert(col_name.clone(), v.to_string());
            }
        }
        attrs
    }

    /// Fetch full view of one indexed entity record.
    #[must_use]
    pub fn get_entity(&self, rec: RecordId) -> Option<EntityRecordView> {
        if rec.as_usize() >= self.record_count() {
            return None;
        }
        let cid = self.record_to_cluster[rec.as_usize()];
        let c_start = self.cluster_off[cid as usize] as usize;
        let c_end = self.cluster_off[cid as usize + 1] as usize;
        Some(EntityRecordView {
            record_id: rec.0,
            record_key: self.record_key(rec).to_string(),
            source: self.record_source(rec).to_string(),
            cluster_id: cid,
            cluster_size: c_end - c_start,
            cluster_confidence: self.cluster_confidence[cid as usize],
            attributes: self.record_attributes(rec),
        })
    }

    /// Fetch full view of one resolved cluster and all its members.
    #[must_use]
    pub fn get_cluster(&self, cid: ClusterId) -> Option<ClusterView> {
        if cid.as_usize() >= self.cluster_count() {
            return None;
        }
        let s = self.cluster_off[cid.as_usize()] as usize;
        let e = self.cluster_off[cid.as_usize() + 1] as usize;
        let members: Vec<EntityRecordView> =
            self.cluster_members[s..e].iter().filter_map(|&r| self.get_entity(RecordId(r))).collect();
        Some(ClusterView {
            cluster_id: cid.0,
            size: members.len(),
            confidence: self.cluster_confidence[cid.as_usize()],
            members,
        })
    }

    /// List clusters ordered by descending member count (for Explorer UI and HTML reports) in `O(C log k)`.
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "cluster count is bounded by u32 ClusterId capacity")]
    pub fn top_clusters(&self, limit: usize, min_size: usize) -> Vec<ClusterView> {
        if limit == 0 {
            return Vec::new();
        }
        // Min-heap on (size ascending, cid descending) so the weakest entry is evicted when len > limit.
        let cap = limit.min(self.cluster_count());
        let mut heap: BinaryHeap<(Reverse<usize>, u32)> = BinaryHeap::with_capacity(cap.saturating_add(1));
        for cid in 0..self.cluster_count() {
            let sz = (self.cluster_off[cid + 1] - self.cluster_off[cid]) as usize;
            if sz < min_size {
                continue;
            }
            heap.push((Reverse(sz), cid as u32));
            if heap.len() > limit {
                heap.pop();
            }
        }
        let mut top: Vec<(usize, u32)> = heap.into_iter().map(|(Reverse(sz), cid)| (sz, cid)).collect();
        top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        top.into_iter().filter_map(|(_, cid)| self.get_cluster(ClusterId(cid))).collect()
    }

    /// Explain the pairwise match score between two indexed records with full Waterfall breakdown.
    #[must_use]
    pub fn explain_ids(&self, left: RecordId, right: RecordId) -> Option<MatchExplanation> {
        if left.as_usize() >= self.record_count() || right.as_usize() >= self.record_count() {
            return None;
        }
        let n_comp = self.model.comparisons.len();
        let mut ln = Vec::with_capacity(n_comp);
        let mut rn = Vec::with_capacity(n_comp);
        let mut lr = Vec::with_capacity(n_comp);
        let mut rr = Vec::with_capacity(n_comp);
        let mut left_swaps: Vec<Option<Cow<'_, str>>> = Vec::with_capacity(n_comp);
        let mut right_swaps: Vec<Option<Cow<'_, str>>> = Vec::with_capacity(n_comp);

        for (c_idx, rule) in self.model.comparisons.iter().enumerate() {
            ln.push(self.norm_value(c_idx, left));
            rn.push(self.norm_value(c_idx, right));
            if let Some(col_idx) = self.comp_cold_col_idx[c_idx] {
                lr.push(self.cold_value(col_idx, left));
                rr.push(self.cold_value(col_idx, right));
            } else {
                lr.push(self.norm_value(c_idx, left));
                rr.push(self.norm_value(c_idx, right));
            }
            if let Some(sc) = self.swap_comp_idx[c_idx] {
                left_swaps.push(Some(Cow::Borrowed(self.norm_value(sc, left))));
                right_swaps.push(Some(Cow::Borrowed(self.norm_value(sc, right))));
            } else if let Some(ci) = self.swap_cold_idx[c_idx] {
                left_swaps.push(Some(normalize_value_cow(self.cold_value(ci, left), rule.normalizer)));
                right_swaps.push(Some(normalize_value_cow(self.cold_value(ci, right), rule.normalizer)));
            } else if rule.swap_column.is_some() {
                left_swaps.push(Some(Cow::Borrowed("")));
                right_swaps.push(Some(Cow::Borrowed("")));
            } else {
                left_swaps.push(None);
                right_swaps.push(None);
            }
        }
        let ls_ref: Vec<Option<&str>> = left_swaps.iter().map(|s| s.as_deref()).collect();
        let rs_ref: Vec<Option<&str>> = right_swaps.iter().map(|s| s.as_deref()).collect();
        let tf_refs = self.tf_col_refs();
        Some(explain_pair_slices_ext(
            &self.model,
            &tf_refs,
            self.record_key(left),
            self.record_key(right),
            &ln,
            &rn,
            &lr,
            &rr,
            &ls_ref,
            &rs_ref,
        ))
    }

    /// Real-time read-only matching of an incoming query record against the `RMATCH01` index.
    ///
    /// Probes `BlockingIndex` via its 4 KiB page-fence table, evaluates candidates with Fellegi-Sunter
    /// + zero-copy POD `TfDict` + `cannot-link`, and returns the top-k hits with full Waterfall explainability.
    #[must_use]
    pub fn match_record(&self, query: &HashMap<String, String>, top_k: usize, min_probability: f64) -> MatchResponse {
        self.match_record_grouped(query, top_k, min_probability, false)
    }

    /// Same as [`RmatchIndex::match_record`], optionally deduplicating hits by `cluster_id`
    /// (`group_by_cluster = true`) so each resolved entity appears at most once (keeping its best-scoring member).
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "online matcher combines blocking probe, pruned scoring, grouping, and explanation"
    )]
    pub fn match_record_grouped(
        &self,
        query: &HashMap<String, String>,
        top_k: usize,
        min_probability: f64,
        group_by_cluster: bool,
    ) -> MatchResponse {
        // Collect and deduplicate candidates using a contiguous `Vec<u32>` + `sort_unstable()` + `dedup()`:
        // zero hash-table overhead AND sorted RecordIds maximize sequential L1/page locality during scoring.
        let mut candidates: Vec<u32> = Vec::with_capacity(64);
        for (pass_idx, rule) in self.model.blocking.iter().enumerate() {
            if let BlockingRule::SortedNeighborhood { column, normalizer, window, stop_tokens, .. } = rule
                && !self.snm_pass_ranges.is_empty()
            {
                let raw = query.get(column).map_or("", String::as_str);
                let norm = normalize_value_cow(raw, *normalizer);
                let filtered = strip_stop_tokens(&norm, stop_tokens);
                candidates.extend_from_slice(self.probe_snm_pass(pass_idx, &filtered, *window));
                continue;
            }
            for hash in query_probe_hashes_for_rule(rule, query) {
                candidates.extend_from_slice(self.probe_blocking_pass(pass_idx, hash));
            }
        }
        candidates.sort_unstable();
        candidates.dedup();

        let candidates_evaluated = candidates.len();
        if candidates_evaluated == 0 || top_k == 0 || min_probability.is_nan() {
            return MatchResponse { candidates_evaluated, hits: Vec::new() };
        }
        let min_prob = min_probability.clamp(0.0, 1.0);
        let min_log2_odds =
            if min_prob <= 0.0 { f64::NEG_INFINITY } else { crate::scoring::prob_to_log2_odds(min_prob) };

        // Pre-normalize query comparison columns (and any swap columns) once
        let n_comp = self.model.comparisons.len();
        let query_raw: Vec<&str> =
            self.model.comparisons.iter().map(|r| query.get(&r.column).map_or("", String::as_str)).collect();
        let query_norm: Vec<Cow<'_, str>> = self
            .model
            .comparisons
            .iter()
            .zip(&query_raw)
            .map(|(r, raw)| normalize_value_cow(raw, r.normalizer))
            .collect();
        let query_norm_ref: Vec<&str> = query_norm.iter().map(Cow::as_ref).collect();
        let query_swap_owned: Vec<Option<Cow<'_, str>>> = self
            .model
            .comparisons
            .iter()
            .map(|r| {
                r.swap_column
                    .as_ref()
                    .map(|sc| normalize_value_cow(query.get(sc).map_or("", String::as_str), r.normalizer))
            })
            .collect();
        let query_swap_ref: Vec<Option<&str>> = query_swap_owned.iter().map(|s| s.as_deref()).collect();

        let tf_refs = self.tf_col_refs();
        let query_vecs: Vec<Option<Vec<f32>>> = self
            .model
            .comparisons
            .iter()
            .enumerate()
            .map(|(c_idx, rule)| {
                if rule.comparator != crate::model::ComparatorKind::CosineVector {
                    return None;
                }
                let raw = query_raw[c_idx];
                let parsed = crate::vector::parse_vector_str(raw, None)?;
                let mut unit = vec![0.0_f32; parsed.len()];
                if crate::vector::normalize_unit_f32(&parsed, &mut unit) { Some(unit) } else { None }
            })
            .collect();

        // Fast score pass over candidates using precompiled scorer + TF-safe suffix pruning + zero-copy TfColRef
        let mut ranked: Vec<(f64, f64, u32)> = Vec::new();
        for &rid in &candidates {
            let rec = RecordId(rid);
            let mut weight = self.compiled_scorer.prior_log2_odds;
            let mut vetoed = false;
            let mut pruned = false;
            for (c_idx, rule) in self.model.comparisons.iter().enumerate() {
                // Online match discards vetoed candidates anyway, so pruning does not need to wait on later vetoes.
                if weight + self.compiled_scorer.suffix_max_weight[c_idx] + 1e-9 < min_log2_odds {
                    pruned = true;
                    break;
                }
                let a = query_norm_ref[c_idx];
                let b = self.norm_value(c_idx, rec);
                let ev =
                    if rule.comparator == crate::model::ComparatorKind::CosineVector && !self.vec_col_meta.is_empty() {
                        let sim = query_vecs[c_idx]
                            .as_deref()
                            .and_then(|qv| self.cosine_query_mapped(c_idx, rec, qv))
                            .map(f64::from);
                        crate::scoring::evaluate_cosine_similarity(rule, sim)
                    } else {
                        let owned_sb;
                        let sb: Option<&str> = if let Some(sc) = self.swap_comp_idx[c_idx] {
                            Some(self.norm_value(sc, rec))
                        } else if let Some(ci) = self.swap_cold_idx[c_idx] {
                            owned_sb = normalize_value_cow(self.cold_value(ci, rec), rule.normalizer);
                            Some(owned_sb.as_ref())
                        } else {
                            None
                        };
                        evaluate_comparison_ext(rule, a, b, None, None, query_swap_ref[c_idx], sb)
                    };
                if ev.vetoed {
                    vetoed = true;
                    break;
                }
                if let Some(lv_idx) = ev.level_idx {
                    let base = self.compiled_scorer.base_bf[c_idx][lv_idx];
                    if self.compiled_scorer.has_tf[c_idx] {
                        let (_, tf_adj) = compute_tf_adjustment_log2_ref(&rule.levels[lv_idx], tf_refs[c_idx], a, b);
                        weight += base + tf_adj;
                    } else {
                        weight += base;
                    }
                }
            }
            if !pruned && !vetoed && weight >= min_log2_odds {
                let prob = log2_odds_to_prob(weight);
                if prob >= min_prob {
                    ranked.push((prob, weight, rid));
                }
            }
        }

        let rank_cmp = |a: &(f64, f64, u32), b: &(f64, f64, u32)| {
            b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)).then_with(|| a.2.cmp(&b.2))
        };

        if group_by_cluster {
            ranked.sort_unstable_by(rank_cmp);
            let mut seen_clusters: FastSet<u32> = FastSet::default();
            let mut deduped = Vec::with_capacity(top_k.min(ranked.len()));
            for entry in ranked {
                let cid = self.record_to_cluster[entry.2 as usize];
                if seen_clusters.insert(cid) {
                    deduped.push(entry);
                    if deduped.len() >= top_k {
                        break;
                    }
                }
            }
            ranked = deduped;
        } else {
            if ranked.len() > top_k {
                ranked.select_nth_unstable_by(top_k, rank_cmp);
                ranked.truncate(top_k);
            }
            ranked.sort_unstable_by(rank_cmp);
        }

        // Materialize Waterfall explanations & ColdAttrs ONLY for the top_k hits!
        let mut hits = Vec::with_capacity(ranked.len());
        for (_, _, rid) in ranked {
            let rec = RecordId(rid);
            let mut rn = Vec::with_capacity(n_comp);
            let mut rr = Vec::with_capacity(n_comp);
            let mut rec_swaps_owned: Vec<Option<Cow<'_, str>>> = Vec::with_capacity(n_comp);
            for (c_idx, &ci_opt) in self.comp_cold_col_idx.iter().enumerate() {
                rn.push(self.norm_value(c_idx, rec));
                if let Some(ci) = ci_opt {
                    rr.push(self.cold_value(ci, rec));
                } else {
                    rr.push(self.norm_value(c_idx, rec));
                }
                if let Some(sc) = self.swap_comp_idx[c_idx] {
                    rec_swaps_owned.push(Some(Cow::Borrowed(self.norm_value(sc, rec))));
                } else if let Some(ci) = self.swap_cold_idx[c_idx] {
                    rec_swaps_owned.push(Some(normalize_value_cow(
                        self.cold_value(ci, rec),
                        self.model.comparisons[c_idx].normalizer,
                    )));
                } else {
                    rec_swaps_owned.push(None);
                }
            }
            let rec_swaps_ref: Vec<Option<&str>> = rec_swaps_owned.iter().map(|s| s.as_deref()).collect();
            let expl = explain_pair_slices_ext(
                &self.model,
                &tf_refs,
                "query",
                self.record_key(rec),
                &query_norm_ref,
                &rn,
                &query_raw,
                &rr,
                &query_swap_ref,
                &rec_swaps_ref,
            );
            let cid = self.record_to_cluster[rec.as_usize()];
            let c_sz = (self.cluster_off[cid as usize + 1] - self.cluster_off[cid as usize]) as usize;
            hits.push(MatchHit {
                record_id: rid,
                record_key: self.record_key(rec).to_string(),
                source: self.record_source(rec).to_string(),
                cluster_id: cid,
                cluster_size: c_sz,
                cluster_confidence: self.cluster_confidence[cid as usize],
                match_weight: expl.match_weight,
                match_probability: expl.match_probability,
                decision: expl.decision,
                attributes: self.record_attributes(rec),
                explanation: expl,
            });
        }

        MatchResponse { candidates_evaluated, hits }
    }

    /// Evaluate cosine similarity between a unit-normalized query vector and an indexed row's stored vector.
    #[must_use]
    fn cosine_query_mapped(&self, comp_idx: usize, rec: RecordId, unit_query: &[f32]) -> Option<f32> {
        let base = comp_idx.checked_mul(4)?;
        let dim = usize::try_from(*self.vec_col_meta.get(base)?).ok()?;
        if dim == 0 || unit_query.len() != dim {
            return None;
        }
        let vals_start = usize::try_from(*self.vec_col_meta.get(base + 1)?).ok()?;
        let bits_start = usize::try_from(*self.vec_col_meta.get(base + 2)?).ok()?;
        let bits_len = usize::try_from(*self.vec_col_meta.get(base + 3)?).ok()?;
        let r = rec.as_usize();
        let word_idx = r >> 6;
        if word_idx >= bits_len {
            return None;
        }
        let word = *self.vec_col_valid_bits.get(bits_start.checked_add(word_idx)?)?;
        if (word & (1u64 << (r & 63))) == 0 {
            return None;
        }
        let row_off = vals_start.checked_add(r.checked_mul(dim)?)?;
        let row_end = row_off.checked_add(dim)?;
        let row_slice = self.vec_col_values.as_slice().get(row_off..row_end)?;
        crate::vector::cosine_unit_f32(row_slice, unit_query)
    }
}

fn pack_vector_columns(vector_cols: &[Option<crate::vector::VectorColumn>]) -> (Vec<u64>, Vec<f32>, Vec<u64>) {
    if !vector_cols.iter().any(Option::is_some) {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut meta = Vec::with_capacity(vector_cols.len() * 4);
    let mut vals = Vec::new();
    let mut bits = Vec::new();
    for vc_opt in vector_cols {
        if let Some(vc) = vc_opt {
            let v_start = vals.len() as u64;
            let b_start = bits.len() as u64;
            let b_len = vc.raw_valid_bits().len() as u64;
            vals.extend_from_slice(vc.raw_values());
            bits.extend_from_slice(vc.raw_valid_bits());
            meta.push(vc.dim() as u64);
            meta.push(v_start);
            meta.push(b_start);
            meta.push(b_len);
        } else {
            meta.extend_from_slice(&[0u64; 4]);
        }
    }
    (meta, vals, bits)
}

pub(crate) fn pack_pod_tf_table(tf_table: &TfTable) -> (Vec<u64>, Vec<u64>, Vec<u32>) {
    let mut meta = Vec::with_capacity(tf_table.per_comparison.len() * 3);
    let mut hashes = Vec::new();
    let mut counts = Vec::new();
    for col in &tf_table.per_comparison {
        let start = hashes.len() as u64;
        let mut entries: Vec<(u64, u32)> = col.counts.iter().filter(|&(_, &c)| c > 1).map(|(&h, &c)| (h, c)).collect();
        entries.sort_unstable();
        for (h, c) in entries {
            hashes.push(h);
            counts.push(c);
        }
        let end = hashes.len() as u64;
        meta.push(col.total_non_null);
        meta.push(start);
        meta.push(end);
    }
    (meta, hashes, counts)
}

#[expect(clippy::cast_possible_truncation, reason = "comparison count fits in u32 TF section header")]
pub(crate) fn encode_empty_legacy_tf_header(tf_col_meta: &[u64], n_comp: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + n_comp * 12);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(n_comp as u32).to_le_bytes());
    for i in 0..n_comp {
        let total = tf_col_meta.get(i * 3).copied().unwrap_or(0);
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out
}

/// True streaming `RMATCH01` file writer: streams arbitrarily large sections straight from disk/slices
/// to a `BufWriter<File>` with running CRC32C and backfills the section directory + header CRC at offset 0.
/// Never buffers the full index file in RAM.
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
pub(crate) struct StreamingRmatchWriter {
    file: Option<io::BufWriter<File>>,
    tmp_path: std::path::PathBuf,
    final_path: std::path::PathBuf,
    dataset: String,
    record_count: u32,
    cluster_count: u32,
    created_at: i64,
    expected_sections: usize,
    cursor: u64,
    entries: Vec<DirEntry>,
    finished: bool,
}

#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
impl Drop for StreamingRmatchWriter {
    fn drop(&mut self) {
        if !self.finished {
            // Close file handle before deleting temp file (required on Windows).
            drop(self.file.take());
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
impl StreamingRmatchWriter {
    #[expect(clippy::cast_possible_truncation, reason = "header padding and section directory sizes fit in usize")]
    pub(crate) fn create(
        final_path: &Path,
        dataset: &str,
        record_count: u32,
        cluster_count: u32,
        expected_sections: usize,
    ) -> io::Result<Self> {
        static STREAM_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        if let Some(parent) = final_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let seq = STREAM_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.{}.{}.stream.tmp",
            final_path.file_name().and_then(|s| s.to_str()).unwrap_or("index"),
            std::process::id(),
            seq
        );
        let tmp_path = final_path.with_file_name(tmp_name);
        let f = File::create(&tmp_path)?;
        let mut w = io::BufWriter::with_capacity(1 << 20, f);

        let dataset_bytes = dataset.as_bytes();
        let header_end = align_up((HEADER_FIXED_BYTES + dataset_bytes.len()) as u64, 8) as usize;
        let dir_end = header_end + expected_sections * DIR_ENTRY_BYTES;
        let meta_end = (dir_end + 8) as u64;
        let first_sec_off = align_up(meta_end, SECTION_ALIGN);
        if let Err(e) = write_zeros(&mut w, first_sec_off as usize) {
            drop(w);
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        Ok(Self {
            file: Some(w),
            tmp_path,
            final_path: final_path.to_path_buf(),
            dataset: dataset.to_string(),
            record_count,
            cluster_count,
            created_at: now_unix(),
            expected_sections,
            cursor: first_sec_off,
            entries: Vec::with_capacity(expected_sections),
            finished: false,
        })
    }

    pub(crate) fn write_slice<T: Pod>(&mut self, kind: SectionKind, slice: &[T]) -> io::Result<()> {
        let bytes = as_bytes(slice);
        let elem_size = u32::try_from(std::mem::size_of::<T>()).unwrap_or(u32::MAX);
        self.write_reader(kind, elem_size, slice.len() as u64, &mut &*bytes)
    }

    pub(crate) fn write_reader<R: Read>(
        &mut self,
        kind: SectionKind,
        elem_size: u32,
        elem_len: u64,
        reader: &mut R,
    ) -> io::Result<()> {
        let file = self.file.as_mut().ok_or_else(|| io::Error::other("StreamingRmatchWriter already closed"))?;
        let aligned = align_up(self.cursor, SECTION_ALIGN);
        if aligned > self.cursor {
            write_zeros(file, usize::try_from(aligned - self.cursor).unwrap_or(0))?;
            self.cursor = aligned;
        }
        let offset = self.cursor;
        let expected_bytes = elem_len.saturating_mul(u64::from(elem_size));
        let mut crc = 0u32;
        let mut written = 0u64;
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            crc = crc32c_update(crc, &buf[..n]);
            file.write_all(&buf[..n])?;
            written += n as u64;
        }
        if written != expected_bytes {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("streaming section {kind:?} wrote {written} bytes, expected {expected_bytes}"),
            ));
        }
        self.cursor += written;
        let flags = if kind.is_optional() { SECTION_OPTIONAL } else { 0 };
        self.entries.push(DirEntry { kind: kind as u32, elem_size, offset, elem_len, checksum: u64::from(crc), flags });
        Ok(())
    }

    /// Write a section by streaming arbitrary chunks via a callback `f(&mut crc_writer)`.
    pub(crate) fn write_streamed<F>(&mut self, kind: SectionKind, elem_size: u32, elem_len: u64, f: F) -> io::Result<()>
    where
        F: FnOnce(&mut CrcStreamWriter<'_>) -> io::Result<()>,
    {
        let file = self.file.as_mut().ok_or_else(|| io::Error::other("StreamingRmatchWriter already closed"))?;
        let aligned = align_up(self.cursor, SECTION_ALIGN);
        if aligned > self.cursor {
            write_zeros(file, usize::try_from(aligned - self.cursor).unwrap_or(0))?;
            self.cursor = aligned;
        }
        let offset = self.cursor;
        let expected_bytes = elem_len.saturating_mul(u64::from(elem_size));
        let mut sw = CrcStreamWriter { inner: file, crc: 0, written: 0 };
        f(&mut sw)?;
        let written = sw.written;
        let crc = sw.crc;
        if written != expected_bytes {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("streamed section {kind:?} wrote {written} bytes, expected {expected_bytes}"),
            ));
        }
        self.cursor += written;
        let flags = if kind.is_optional() { SECTION_OPTIONAL } else { 0 };
        self.entries.push(DirEntry { kind: kind as u32, elem_size, offset, elem_len, checksum: u64::from(crc), flags });
        Ok(())
    }

    #[expect(clippy::cast_possible_truncation, reason = "header counts and alignment padding fit in u32/usize")]
    pub(crate) fn finish(mut self) -> io::Result<u64> {
        if self.entries.len() != self.expected_sections {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "StreamingRmatchWriter expected {} sections, got {}",
                    self.expected_sections,
                    self.entries.len()
                ),
            ));
        }
        let mut bw = self.file.take().ok_or_else(|| io::Error::other("StreamingRmatchWriter already closed"))?;
        let final_aligned = align_up(self.cursor, SECTION_ALIGN);
        if final_aligned > self.cursor {
            write_zeros(&mut bw, (final_aligned - self.cursor) as usize)?;
            self.cursor = final_aligned;
        }
        bw.flush()?;
        let mut raw_file = bw.into_inner().map_err(io::IntoInnerError::into_error)?;

        let has_pod_tf = self.entries.iter().any(|e| e.kind == SectionKind::TfColMeta as u32 && e.elem_len > 0);
        let header_flags = COMPAT_FLAG_CHECKSUM_CRC32C | if has_pod_tf { INCOMPAT_FLAG_POD_TF } else { 0 };

        let dataset_bytes = self.dataset.as_bytes();
        let dataset_len_u32 = u32::try_from(dataset_bytes.len())
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "RMATCH01: dataset tag exceeds u32::MAX bytes"))?;
        let header_end = align_up((HEADER_FIXED_BYTES + dataset_bytes.len()) as u64, 8) as usize;
        let dir_end = header_end + self.entries.len() * DIR_ENTRY_BYTES;
        let mut hdr = Vec::with_capacity(dir_end + 8);
        hdr.extend_from_slice(RMATCH_MAGIC);
        hdr.extend_from_slice(&RMATCH_FORMAT_VERSION.to_le_bytes());
        hdr.extend_from_slice(&header_flags.to_le_bytes());
        hdr.extend_from_slice(&self.record_count.to_le_bytes());
        hdr.extend_from_slice(&self.cluster_count.to_le_bytes());
        hdr.extend_from_slice(&self.created_at.to_le_bytes());
        hdr.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&dataset_len_u32.to_le_bytes());
        hdr.extend_from_slice(dataset_bytes);
        hdr.resize(header_end, 0);
        for e in &self.entries {
            hdr.extend_from_slice(&e.kind.to_le_bytes());
            hdr.extend_from_slice(&e.elem_size.to_le_bytes());
            hdr.extend_from_slice(&e.offset.to_le_bytes());
            hdr.extend_from_slice(&e.elem_len.to_le_bytes());
            hdr.extend_from_slice(&e.checksum.to_le_bytes());
            hdr.extend_from_slice(&e.flags.to_le_bytes());
        }
        let hdr_crc = u64::from(crc32c(&hdr));
        hdr.extend_from_slice(&hdr_crc.to_le_bytes());

        raw_file.seek(SeekFrom::Start(0))?;
        raw_file.write_all(&hdr)?;
        raw_file.flush()?;
        drop(raw_file);

        fs::rename(&self.tmp_path, &self.final_path)?;
        self.finished = true;
        Ok(self.cursor)
    }
}

#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
pub(crate) struct CrcStreamWriter<'a> {
    inner: &'a mut io::BufWriter<File>,
    crc: u32,
    written: u64,
}

#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
impl CrcStreamWriter<'_> {
    #[inline]
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.crc = crc32c_update(self.crc, bytes);
        self.inner.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }

    #[inline]
    pub(crate) fn write_pod<T: Pod>(&mut self, slice: &[T]) -> io::Result<()> {
        self.write_bytes(as_bytes(slice))
    }
}

struct PendingSec<'a> {
    kind: SectionKind,
    elem_size: u32,
    elem_len: u64,
    bytes: &'a [u8],
}

impl<'a> PendingSec<'a> {
    fn from_slice<T: Pod>(kind: SectionKind, slice: &'a [T]) -> Self {
        Self {
            kind,
            elem_size: u32::try_from(std::mem::size_of::<T>()).unwrap_or(u32::MAX),
            elem_len: slice.len() as u64,
            bytes: as_bytes(slice),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DirEntry {
    kind: u32,
    elem_size: u32,
    offset: u64,
    elem_len: u64,
    checksum: u64,
    flags: u64,
}

enum Backing<'a> {
    #[cfg(feature = "mmap")]
    Mmap(Arc<Mmap>),
    Shared(Arc<[u8]>),
    Slice(&'a [u8]),
}

impl Backing<'_> {
    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(feature = "mmap")]
            Self::Mmap(m) => m.as_ref(),
            Self::Shared(b) => b.as_ref(),
            Self::Slice(s) => s,
        }
    }

    fn region<T: Pod>(&self, e: DirEntry) -> io::Result<Region<T>> {
        let bad = || io::Error::new(ErrorKind::InvalidData, format!("RMATCH01: invalid region for section {}", e.kind));
        if e.elem_size as usize != std::mem::size_of::<T>() {
            return Err(bad());
        }
        let start = usize::try_from(e.offset).map_err(|_| bad())?;
        let elem_len = usize::try_from(e.elem_len).map_err(|_| bad())?;
        match self {
            #[cfg(feature = "mmap")]
            Self::Mmap(m) => Region::from_mmap(Arc::clone(m), start, elem_len).ok_or_else(bad),
            Self::Shared(b) => Region::from_shared_bytes(Arc::clone(b), start, elem_len).ok_or_else(bad),
            Self::Slice(s) => {
                let byte_len = elem_len.checked_mul(std::mem::size_of::<T>()).ok_or_else(bad)?;
                let end = start.checked_add(byte_len).ok_or_else(bad)?;
                if end > s.len() {
                    return Err(bad());
                }
                Region::from_le_bytes(&s[start..end]).ok_or_else(bad)
            }
        }
    }
}

fn validate_offsets_u64(offsets: &[u64], max_len: u64, label: &str) -> io::Result<()> {
    if offsets.first().copied().is_some_and(|first| first != 0) {
        return Err(io::Error::new(ErrorKind::InvalidData, format!("RMATCH01: initial offset in {label} must be 0")));
    }
    let mut prev = 0u64;
    for &v in offsets {
        if v < prev || v > max_len {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("RMATCH01: invalid monotonic offset in {label}"),
            ));
        }
        prev = v;
    }
    Ok(())
}

fn validate_offsets_u32(offsets: &[u32], max_len: u32, label: &str) -> io::Result<()> {
    if offsets.first().copied().is_some_and(|first| first != 0) {
        return Err(io::Error::new(ErrorKind::InvalidData, format!("RMATCH01: initial offset in {label} must be 0")));
    }
    let mut prev = 0u32;
    for &v in offsets {
        if v < prev || v > max_len {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("RMATCH01: invalid monotonic offset in {label}"),
            ));
        }
        prev = v;
    }
    Ok(())
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let slice = bytes.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7]]))
}

#[inline]
fn read_i64_le(bytes: &[u8], off: usize) -> Option<i64> {
    let slice = bytes.get(off..off.checked_add(8)?)?;
    Some(i64::from_le_bytes([slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7]]))
}

const fn checked_align_up(v: u64, align: u64) -> Option<u64> {
    match v.checked_add(align - 1) {
        Some(added) => Some(added & !(align - 1)),
        None => None,
    }
}

const fn align_up(v: u64, align: u64) -> u64 {
    (v + (align - 1)) & !(align - 1)
}

fn write_zeros<W: Write>(w: &mut W, mut count: usize) -> io::Result<()> {
    const ZEROS: [u8; 64] = [0u8; 64];
    while count > 0 {
        let n = count.min(ZEROS.len());
        w.write_all(&ZEROS[..n])?;
        count -= n;
    }
    Ok(())
}

fn now_unix() -> i64 {
    #[cfg(not(target_family = "wasm"))]
    {
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
    }
    #[cfg(target_family = "wasm")]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{ClusterConfig, cluster_records};
    use crate::normalize::compute_iin_bin_check_digit;
    use crate::scoring::score_pair_fast;

    fn iin(prefix11: &str) -> String {
        format!("{prefix11}{}", compute_iin_bin_check_digit(prefix11).unwrap())
    }

    #[test]
    fn rmatch01_roundtrip_crc32c_and_realtime_match() {
        let model = ModelSpec::default_person_kz();
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("crm");
        let iin1 = iin("90051430012");
        let iin2 = iin("88022040055");
        t.push_row("p1", s, &["Нұрлан Ахметов", &iin1, "1990-05-14", "+7 701 555 12 34", "Астана"]);
        t.push_row("p2", s, &["Nurlan Akhmetov", &iin1, "14.05.1990", "87015551234", "Astana"]);
        t.push_row("p3", s, &["Алия Серикова", &iin2, "1988-02-20", "+7 702 111 22 33", "Алматы"]);

        let norm = NormalizedColumns::build(&t, &model);
        let tf = TfTable::build(&norm, &model);
        let p01 = score_pair_fast(&model, &norm, &tf, RecordId(0), RecordId(1));
        let cl = cluster_records(t.len(), &[p01], &[], &ClusterConfig::default());

        let idx = RmatchIndex::build("test_kz", &t, &model, &cl, BlockingStats::default());
        let bytes = idx.to_bytes().expect("serialize RMATCH01");

        // Verify full CRC32C open
        let loaded = RmatchIndex::open_bytes(&bytes, VerifyMode::Full).expect("open RMATCH01");
        assert_eq!(loaded.record_count(), 3);
        assert_eq!(loaded.cluster_count(), 2);
        assert_eq!(loaded.resolve_key("p2"), Some(RecordId(1)));

        // Real-time match query with Latin transliteration & missing IIN
        let q = HashMap::from([
            ("name".into(), "NURLAN AHMETOV".into()),
            ("dob".into(), "1990-05-14".into()),
            ("phone".into(), "8 701 555 12 34".into()),
            ("city".into(), "Astana".into()),
        ]);
        let resp = loaded.match_record(&q, 5, 0.5);
        assert!(resp.candidates_evaluated >= 2);
        assert!(!resp.hits.is_empty());
        assert_eq!(resp.hits[0].cluster_id, loaded.record_to_cluster[0]);
        assert!(resp.hits[0].match_probability > 0.90);

        // Corrupt a byte inside the ModelSection payload (section 0 starts immediately after header+dir aligned to 64)
        let mut corrupted = bytes.clone();
        let mid = corrupted.len() / 2;
        corrupted[mid] ^= 0xFF;
        assert!(RmatchIndex::open_bytes(&corrupted, VerifyMode::Full).is_err());

        // Corrupt a byte in the header -> even HeaderOnly must reject!
        let mut bad_hdr = bytes.clone();
        bad_hdr[16] ^= 0x01;
        assert!(RmatchIndex::open_bytes(&bad_hdr, VerifyMode::HeaderOnly).is_err());
    }

    #[test]
    fn snm_online_probe_finds_prefix_typo_and_tf_fast_pass_matches_waterfall() {
        // 1. Test true SNM sorted-key probe when first 4 characters differ ("atmetov" vs "ahmetov")
        let mut model = ModelSpec::default_person_kz();
        model.blocking = vec![BlockingRule::SortedNeighborhood {
            name: "snm_name".into(),
            column: "name".into(),
            normalizer: crate::normalize::NormalizeMode::NameTokens,
            window: 4,
            max_block_size: 200,
            stop_tokens: Vec::new(),
        }];
        // Also enable TF on fuzzy name level to verify fast-pass and Waterfall compute identical TF!
        model.comparisons[1].levels[1].tf_adjustment = true;
        model.comparisons[1].levels[1].tf_weight = 1.0;

        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("crm");
        // Populate >= 50 records with common name so TF activates (>= MIN_TF_POPULATION)
        for i in 0..55 {
            t.push_row(&format!("common_{i}"), s, &["Ахметов Нұрлан", "", "1980-01-01", "", "Алматы"]);
        }
        // Add rare target with similar name ("Атметов Нұрлан" differs at char index 1 -> 4-char prefix "atme" != "ahme"!)
        t.push_row("target", s, &["Атметов Нұрлан", "", "1990-05-14", "+7 701 555 12 34", "Астана"]);

        let cl = cluster_records(t.len(), &[], &[], &ClusterConfig::default());
        let idx = RmatchIndex::build("snm_tf", &t, &model, &cl, BlockingStats::default());
        let bytes = idx.to_bytes().unwrap();
        let opened = RmatchIndex::open_bytes(&bytes, VerifyMode::Full).unwrap();

        // Query has common name "Ахметов Нұрлан" matching rare target "Атметов Нұрлан" via SNM despite differing 4-char prefix!
        let q = HashMap::from([
            ("name".into(), "Ахметов Нұрлан".into()),
            ("dob".into(), "1990-05-14".into()),
            ("phone".into(), "87015551234".into()),
            ("city".into(), "Astana".into()),
        ]);
        let resp = opened.match_record(&q, 10, 0.5);
        let hit = resp.hits.iter().find(|h| h.record_key == "target").expect("SNM online probe must find char-1 typo");
        assert!(
            (hit.match_probability - hit.explanation.match_probability).abs() < 1e-12,
            "fast-pass probability must match Waterfall explanation"
        );
        for h in &resp.hits {
            assert!(
                h.match_probability >= 0.5,
                "hit probability {} fell below min_probability 0.5",
                h.match_probability
            );
        }
    }

    #[test]
    fn structural_verify_rejects_out_of_range_cluster_id_with_valid_header_crc() {
        let model = ModelSpec::default_person_kz();
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("crm");
        t.push_row("p1", s, &["Нұрлан Ахметов", "", "1990-05-14", "+7 701 555 12 34", "Астана"]);
        let cl = cluster_records(t.len(), &[], &[], &ClusterConfig::default());
        let idx = RmatchIndex::build("corrupt_test", &t, &model, &cl, BlockingStats::default());
        let mut bytes = idx.to_bytes().unwrap();

        // Locate RecordToCluster (kind == 20) section offset from directory and corrupt its cluster_id to 999
        let section_count = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
        let dataset_len = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
        let header_end = usize::try_from(align_up((HEADER_FIXED_BYTES + dataset_len) as u64, 8)).unwrap();
        let mut r2c_offset = None;
        for i in 0..section_count {
            let off = header_end + i * DIR_ENTRY_BYTES;
            let kind = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            if kind == SectionKind::RecordToCluster as u32 {
                r2c_offset =
                    Some(usize::try_from(u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap())).unwrap());
                break;
            }
        }
        let r2c_off = r2c_offset.expect("RecordToCluster section");
        bytes[r2c_off..r2c_off + 4].copy_from_slice(&999u32.to_le_bytes());

        // Header CRC32C is still valid, so Structural mode MUST catch the out-of-range cluster_id!
        let err = RmatchIndex::open_bytes(&bytes, VerifyMode::Structural).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn match_record_excludes_vetoed_hits_and_persists_histogram_telemetry() {
        let model = ModelSpec::default_person_kz();
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("crm");
        let iin1 = iin("90051430012");
        let iin2 = iin("90051430099");
        t.push_row("p1", s, &["Нұрлан Ахметов", &iin1, "1990-05-14", "+7 701 555 12 34", "Астана"]);
        t.push_row("p2", s, &["Nurlan Akhmetov", &iin2, "1990-05-14", "+7 701 555 12 34", "Astana"]);

        let res = crate::pipeline::run_resolution(&t, &model, &crate::pipeline::RunOptions::default()).unwrap();
        let norm = NormalizedColumns::build(&t, &model);
        let idx = RmatchIndex::build_with_parts(
            "veto_hist",
            &t,
            &model,
            &norm,
            res.tf_table,
            &res.clusters,
            res.blocking_stats,
            &res.scored_pairs,
        );
        let bytes = idx.to_bytes().unwrap();
        let opened = RmatchIndex::open_bytes(&bytes, VerifyMode::Full).unwrap();
        assert_eq!(opened.metadata.veto_count, 1, "veto_count must be persisted in IndexMetadata");

        // Query with iin1 against p2 (iin2): even with min_probability=0.0, vetoed record p2 MUST NOT be returned
        let q = HashMap::from([
            ("name".into(), "Нұрлан Ахметов".into()),
            ("iin_bin".into(), iin1),
            ("dob".into(), "1990-05-14".into()),
            ("phone".into(), "+7 701 555 12 34".into()),
            ("city".into(), "Астана".into()),
        ]);
        let resp = opened.match_record(&q, 10, 0.0);
        assert!(resp.hits.iter().any(|h| h.record_key == "p1"));
        assert!(!resp.hits.iter().any(|h| h.record_key == "p2"), "vetoed hit must be excluded even at min_prob=0.0");
        assert!(opened.match_record(&q, 10, f64::NAN).hits.is_empty());

        let html = crate::pipeline::render_html_report_from_index(&opened);
        assert!(html.contains(".9–1.0"));
        assert!(!html.contains(".9–.10"));

        // Huge limit (usize::MAX) must not overflow or OOM in top_clusters / top_clusters_from_table
        assert_eq!(opened.top_clusters(usize::MAX, 1).len(), opened.cluster_count());
        assert_eq!(
            crate::pipeline::top_clusters_from_table(&t, &res.clusters, usize::MAX, 1).len(),
            res.clusters.cluster_count()
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "end-to-end legacy RMATCH01 synthesis and upgrade test")]
    fn legacy_rmatch01_without_pod_tf_opens_matches_and_reserializes_cleanly() {
        let model = ModelSpec::default_person_kz();
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("crm");
        for i in 0..60 {
            t.push_row(&format!("common_{i}"), s, &["Ахметов Нұрлан", "", "1990-05-14", "", "Астана"]);
        }
        t.push_row("rare_0", s, &["Сейтқазиев Ерболат", "", "1985-03-10", "+77019998877", "Алматы"]);

        let cl = cluster_records(t.len(), &[], &[], &ClusterConfig::default());
        let idx = RmatchIndex::build("legacy_compat", &t, &model, &cl, BlockingStats::default());
        let modern_bytes = idx.to_bytes().unwrap();
        let modern_opened = RmatchIndex::open_bytes(&modern_bytes, VerifyMode::Full).unwrap();

        // Synthesize a genuine legacy RMATCH01 image: keep sections 1..40 only (drop 41..43)
        // and write full legacy TfTable::to_bytes() into section 2 (TfDictSection).
        let legacy_tf = idx.tf_table.to_bytes();
        let model_payload = ModelSectionPayload {
            model: idx.model.clone(),
            column_names: idx.column_names.clone(),
            source_names: idx.source_names.clone(),
        };
        let model_bytes = serde_json::to_vec(&model_payload).unwrap();
        let meta_bytes = serde_json::to_vec(&idx.metadata).unwrap();
        let legacy_secs: Vec<PendingSec<'_>> = vec![
            PendingSec::from_slice(SectionKind::ModelSection, &model_bytes),
            PendingSec::from_slice(SectionKind::TfDictSection, &legacy_tf),
            PendingSec::from_slice(SectionKind::BlockPassRanges, &idx.block_pass_ranges),
            PendingSec::from_slice(SectionKind::BlockPostingKeys, &idx.block_posting_keys),
            PendingSec::from_slice(SectionKind::BlockFenceIndex, &idx.block_fence_index),
            PendingSec::from_slice(SectionKind::BlockFenceRanges, &idx.block_fence_ranges),
            PendingSec::from_slice(SectionKind::BlockPostingOff, &idx.block_posting_off),
            PendingSec::from_slice(SectionKind::BlockPostingRecs, &idx.block_posting_recs),
            PendingSec::from_slice(SectionKind::RecordKeyBlob, &idx.key_blob),
            PendingSec::from_slice(SectionKind::RecordKeyOff, &idx.key_off),
            PendingSec::from_slice(SectionKind::RecordKeyHashes, &idx.key_hashes),
            PendingSec::from_slice(SectionKind::RecordKeyIds, &idx.key_ids),
            PendingSec::from_slice(SectionKind::RecordSourceIds, &idx.source_ids),
            PendingSec::from_slice(SectionKind::NormColBlob, &idx.norm_blob),
            PendingSec::from_slice(SectionKind::NormColOff, &idx.norm_off),
            PendingSec::from_slice(SectionKind::RecordToCluster, &idx.record_to_cluster),
            PendingSec::from_slice(SectionKind::ClusterOff, &idx.cluster_off),
            PendingSec::from_slice(SectionKind::ClusterMembers, &idx.cluster_members),
            PendingSec::from_slice(SectionKind::ClusterConfidence, &idx.cluster_confidence),
            PendingSec::from_slice(SectionKind::ColdAttrBlob, &idx.cold_blob),
            PendingSec::from_slice(SectionKind::ColdAttrOff, &idx.cold_off),
            PendingSec::from_slice(SectionKind::MetadataJson, &meta_bytes),
        ];

        let ds = idx.provenance.dataset.as_bytes();
        let header_end = usize::try_from(align_up((HEADER_FIXED_BYTES + ds.len()) as u64, 8)).unwrap();
        let dir_end = header_end + legacy_secs.len() * DIR_ENTRY_BYTES;
        let mut cursor = align_up((dir_end + 8) as u64, SECTION_ALIGN);
        let mut entries = Vec::with_capacity(legacy_secs.len());
        for sec in &legacy_secs {
            let off = cursor;
            entries.push(DirEntry {
                kind: sec.kind as u32,
                elem_size: sec.elem_size,
                offset: off,
                elem_len: sec.elem_len,
                checksum: u64::from(crc32c(sec.bytes)),
                flags: if sec.kind.is_optional() { SECTION_OPTIONAL } else { 0 },
            });
            cursor = align_up(off + sec.bytes.len() as u64, SECTION_ALIGN);
        }
        let mut legacy_buf = Vec::new();
        legacy_buf.extend_from_slice(RMATCH_MAGIC);
        legacy_buf.extend_from_slice(&RMATCH_FORMAT_VERSION.to_le_bytes());
        legacy_buf.extend_from_slice(&COMPAT_FLAG_CHECKSUM_CRC32C.to_le_bytes());
        legacy_buf.extend_from_slice(&idx.provenance.record_count.to_le_bytes());
        legacy_buf.extend_from_slice(&idx.provenance.cluster_count.to_le_bytes());
        legacy_buf.extend_from_slice(&idx.provenance.created_at.to_le_bytes());
        legacy_buf.extend_from_slice(&u32::try_from(entries.len()).unwrap().to_le_bytes());
        legacy_buf.extend_from_slice(&u32::try_from(ds.len()).unwrap().to_le_bytes());
        legacy_buf.extend_from_slice(ds);
        legacy_buf.resize(header_end, 0);
        for e in &entries {
            legacy_buf.extend_from_slice(&e.kind.to_le_bytes());
            legacy_buf.extend_from_slice(&e.elem_size.to_le_bytes());
            legacy_buf.extend_from_slice(&e.offset.to_le_bytes());
            legacy_buf.extend_from_slice(&e.elem_len.to_le_bytes());
            legacy_buf.extend_from_slice(&e.checksum.to_le_bytes());
            legacy_buf.extend_from_slice(&e.flags.to_le_bytes());
        }
        let hdr_crc = u64::from(crc32c(&legacy_buf));
        legacy_buf.extend_from_slice(&hdr_crc.to_le_bytes());
        for (sec, e) in legacy_secs.iter().zip(&entries) {
            legacy_buf.resize(usize::try_from(e.offset).unwrap(), 0);
            legacy_buf.extend_from_slice(sec.bytes);
        }
        legacy_buf.resize(usize::try_from(cursor).unwrap(), 0);

        let legacy_opened = RmatchIndex::open_bytes(&legacy_buf, VerifyMode::Full).expect("open legacy RMATCH01");
        assert!(legacy_opened.tf_col_meta.is_empty());
        assert!(!legacy_opened.tf_table.per_comparison.is_empty());

        let q = HashMap::from([
            ("name".into(), "Ахметов Нұрлан".into()),
            ("dob".into(), "1990-05-14".into()),
            ("city".into(), "Астана".into()),
        ]);
        let r_mod = modern_opened.match_record(&q, 5, 0.1);
        let r_leg = legacy_opened.match_record(&q, 5, 0.1);
        assert!(!r_leg.hits.is_empty());
        assert!((r_mod.hits[0].match_weight - r_leg.hits[0].match_weight).abs() < 1e-9);

        // Re-serializing a legacy-opened index MUST upgrade cleanly to POD TF and re-open identically!
        let upgraded_bytes = legacy_opened.to_bytes().expect("reserialize legacy RMATCH01");
        let upgraded = RmatchIndex::open_bytes(&upgraded_bytes, VerifyMode::Full).expect("open upgraded RMATCH01");
        assert!(!upgraded.tf_col_meta.is_empty());
        let r_upg = upgraded.match_record(&q, 5, 0.1);
        assert!((r_mod.hits[0].match_weight - r_upg.hits[0].match_weight).abs() < 1e-9);
        // Header flags must advertise INCOMPAT_FLAG_POD_TF so v0.1 readers fail closed instead of mis-scoring TF.
        let hdr_flags = u32::from_le_bytes(upgraded_bytes[12..16].try_into().unwrap());
        assert_ne!(hdr_flags & INCOMPAT_FLAG_POD_TF, 0);

        // Malicious dataset_len = u32::MAX must be rejected cleanly without overflow/panic (even on wasm32).
        let mut crafted = vec![0u8; 64];
        crafted[0..8].copy_from_slice(RMATCH_MAGIC);
        crafted[8..12].copy_from_slice(&RMATCH_FORMAT_VERSION.to_le_bytes());
        crafted[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(RmatchIndex::open_bytes(&crafted, VerifyMode::HeaderOnly).is_err());
    }

    #[test]
    fn open_bytes_rejects_overflowing_header_fields_cleanly() {
        // dataset_len = u32::MAX must return InvalidData without integer overflow (especially on wasm32)
        let mut hdr = vec![0u8; HEADER_FIXED_BYTES + 16];
        hdr[0..8].copy_from_slice(RMATCH_MAGIC);
        hdr[8..12].copy_from_slice(&RMATCH_FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&COMPAT_FLAG_CHECKSUM_CRC32C.to_le_bytes());
        hdr[32..36].copy_from_slice(&0u32.to_le_bytes()); // section_count = 0
        hdr[36..40].copy_from_slice(&u32::MAX.to_le_bytes()); // dataset_len = u32::MAX
        let err = RmatchIndex::open_bytes(&hdr, VerifyMode::HeaderOnly).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);

        // dataset_len = u32::MAX - 39 (tests align_up near 32-bit wrap)
        hdr[36..40].copy_from_slice(&(u32::MAX - 39).to_le_bytes());
        let err = RmatchIndex::open_bytes(&hdr, VerifyMode::HeaderOnly).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);

        // section_count > MAX_SECTION_COUNT
        hdr[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
        hdr[36..40].copy_from_slice(&0u32.to_le_bytes());
        let err = RmatchIndex::open_bytes(&hdr, VerifyMode::HeaderOnly).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn public_probe_and_value_lookups_handle_extreme_indices_and_corrupt_csr_cleanly() {
        let model = ModelSpec::default_person_kz();
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = t.intern_source("crm");
        t.push_row("p1", s, &["Нұрлан Ахметов", "", "1990-05-14", "+7 701 555 12 34", "Астана"]);
        let cl = cluster_records(t.len(), &[], &[], &ClusterConfig::default());
        let idx = RmatchIndex::build("bounds_test", &t, &model, &cl, BlockingStats::default());

        // Extreme pass_idx values (including usize::MAX / 2 + 1 which wraps `pass_idx * 2` to 0)
        // must never overflow or wrap around to pass 0.
        for bad_idx in [usize::MAX, usize::MAX - 1, usize::MAX / 2, (usize::MAX / 2) + 1] {
            assert_eq!(idx.probe_blocking_pass(bad_idx, 0), &[] as &[u32]);
            assert_eq!(idx.probe_snm_pass(bad_idx, "nurlan", 4), &[] as &[u32]);
            assert!(idx.tf_col(bad_idx).is_none());
            assert_eq!(idx.norm_value(bad_idx, RecordId(0)), "");
            assert_eq!(idx.cold_value(bad_idx, RecordId(0)), "");
        }
        assert_eq!(idx.norm_value(0, RecordId(u32::MAX)), "");
        assert_eq!(idx.cold_value(0, RecordId(u32::MAX)), "");

        // Corrupt ClusterOff[0] = 1 (still monotonic with ClusterOff[1] = 1) must be rejected by Structural verify.
        let mut bytes = idx.to_bytes().unwrap();
        let section_count = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
        let dataset_len = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
        let header_end = usize::try_from(align_up((HEADER_FIXED_BYTES + dataset_len) as u64, 8)).unwrap();
        let mut coff_offset = None;
        for i in 0..section_count {
            let off = header_end + i * DIR_ENTRY_BYTES;
            let kind = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            if kind == SectionKind::ClusterOff as u32 {
                coff_offset =
                    Some(usize::try_from(u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap())).unwrap());
                break;
            }
        }
        let coff = coff_offset.expect("ClusterOff section");
        bytes[coff..coff + 4].copy_from_slice(&1u32.to_le_bytes());
        let err = RmatchIndex::open_bytes(&bytes, VerifyMode::Structural).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);

        // Duplicate section kind in directory (with recomputed header CRC) must be rejected.
        let mut dup_bytes = idx.to_bytes().unwrap();
        let dir_end = header_end + section_count * DIR_ENTRY_BYTES;
        let kind0 = dup_bytes[header_end..header_end + 4].to_vec();
        dup_bytes[header_end + DIR_ENTRY_BYTES..header_end + DIR_ENTRY_BYTES + 4].copy_from_slice(&kind0);
        let new_crc = u64::from(crc32c(&dup_bytes[0..dir_end]));
        dup_bytes[dir_end..dir_end + 8].copy_from_slice(&new_crc.to_le_bytes());
        let dup_err = RmatchIndex::open_bytes(&dup_bytes, VerifyMode::HeaderOnly).unwrap_err();
        assert_eq!(dup_err.kind(), ErrorKind::InvalidData);
    }
}
