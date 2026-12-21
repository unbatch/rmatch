//! Native `RGRAPH01` binary snapshot exporter (`--emit-rgraph`).
//!
//! Produces a 100% spec-compliant, CRC32C-verified, sorted dual-arc CSR `RGRAPH01` file directly
//! consumable by `rgraph` / `rgraphd` (`< 1 ms` mmap open) with zero ETL glue:
//!
//! - 2-pass flat CSR construction (no `Vec<Vec<...>>` per-node heap fragmentation) + streaming disk writer.
//! - Nodes:
//!   - `GoldenEntity` (`label = 1`, `NodeHotScores` = cluster confidence, `NodeAttrs` = `cluster_size`, `confidence`, and surviving Golden fields)
//!   - `SourceRecord` (`label = 2`, `NodeAttrs` = `source`, `record_key`)
//!   - `Attribute` (`label = 3`, degree-penalized!)
//! - Edges:
//!   - `RESOLVED_AS` (`SourceRecord -> GoldenEntity`, directed, `EdgeAttrs` = `confidence`)
//!   - `POSSIBLE_MATCH` (`SourceRecord <-> SourceRecord`, undirected, `EdgeAttrs` = `match_probability`, `match_weight`)
//!   - `HAS_ATTR` (`SourceRecord -> Attribute`, directed)
//!   - Optional `CANNOT_LINK` (`SourceRecord <-> SourceRecord`, undirected, when `model.rgraph_emit_cannot_link = true`)
//! - Native optional `MetadataJson` (section 28) and compressed Roaring/bitpacked `LabelIndex` (section 35) verified by `rgraph inspect --verify`.

use std::collections::{HashMap, HashSet};
#[cfg(not(target_family = "wasm"))]
use std::fs::{self, File};
use std::io::{self, Write};
#[cfg(not(target_family = "wasm"))]
use std::path::Path;
#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cluster::{ClusterResult, GoldenRecord};
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
use crate::external::{ExternalRecordStore, ExternalResolutionOutput, stream_golden_records};
use crate::hash::{crc32c, fnv1a_64};
use crate::model::ModelSpec;
use crate::normalize::normalize_value_cow;
use crate::region::{Pod, as_bytes};
use crate::scoring::ScoredPair;
use crate::storage::{RecordId, RecordTable};

const RGRAPH_MAGIC: &[u8; 8] = b"RGRAPH01";
const RGRAPH_FORMAT_VERSION: u32 = 1;
const COMPAT_FLAG_SORTED_CSR: u32 = 1 << 16;
const COMPAT_FLAG_CHECKSUM_CRC32C: u32 = 1 << 17;
const SECTION_OPTIONAL: u64 = 1 << 0;
const SECTION_ALIGN: u64 = 64;
const HEADER_FIXED_BYTES: usize = 44;
const DIR_ENTRY_BYTES: usize = 40;
const FORWARD_BIT: u8 = 0x80;

const LABEL_GOLDEN_ENTITY: u8 = 1;
const LABEL_SOURCE_RECORD: u8 = 2;
const LABEL_ATTRIBUTE: u8 = 3;

const ETYPE_RESOLVED_AS: u8 = 0;
const ETYPE_POSSIBLE_MATCH: u8 = 1;
const ETYPE_HAS_ATTR: u8 = 2;
const ETYPE_CANNOT_LINK: u8 = 3;

const VAL_TAG_STRING: u8 = 1;
const VAL_TAG_INT: u8 = 2;
const VAL_TAG_FLOAT: u8 = 3;
const VAL_TAG_BOOL: u8 = 4;

/// Summary of an exported `RGRAPH01` snapshot.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RgraphExportStats {
    pub nodes: u32,
    pub edges: u64,
    pub golden_entities: u32,
    pub source_records: u32,
    pub attribute_nodes: u32,
    pub bytes_written: u64,
}

/// Single-copy string interner storing every string once inside flat `blob` + `off` with an open-addressed
/// `u32` slot table (eliminates the duplicate `HashMap<String, u32>` heap copy, halving export peak RSS).
struct DictBuilder {
    /// Open-addressed hash table storing interned string IDs (`u32::MAX` = empty slot), power-of-2 length.
    slots: Vec<u32>,
    count: usize,
    blob: Vec<u8>,
    off: Vec<u64>,
}

const EMPTY_SLOT: u32 = u32::MAX;

impl DictBuilder {
    fn new() -> Self {
        Self { slots: vec![EMPTY_SLOT; 64], count: 0, blob: Vec::new(), off: vec![0u64] }
    }

    #[inline]
    #[expect(clippy::cast_possible_truncation, reason = "in-memory dictionary blob offsets fit in usize")]
    fn bytes_of(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        let s = self.off[idx] as usize;
        let e = self.off[idx + 1] as usize;
        &self.blob[s..e]
    }

    #[expect(clippy::cast_possible_truncation, reason = "power-of-two hash table mask uses only low hash bits")]
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        for id in 0..self.count as u32 {
            let h = fnv1a_64(self.bytes_of(id)) as usize;
            let mut pos = h & mask;
            while new_slots[pos] != EMPTY_SLOT {
                pos = (pos + 1) & mask;
            }
            new_slots[pos] = id;
        }
        self.slots = new_slots;
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "interned dictionary ID is asserted < EMPTY_SLOT (u32::MAX) and table mask uses low hash bits"
    )]
    fn intern(&mut self, s: &str) -> u32 {
        assert!(self.count < EMPTY_SLOT as usize, "DictBuilder capacity exceeded");
        // Keep load factor <= 0.70 for O(1) probing.
        if (self.count as u64 + 1) * 10 > (self.slots.len() as u64) * 7 {
            self.grow();
        }
        let target = s.as_bytes();
        let mask = self.slots.len() - 1;
        let mut pos = (fnv1a_64(target) as usize) & mask;
        loop {
            let entry = self.slots[pos];
            if entry == EMPTY_SLOT {
                let id = self.count as u32;
                self.blob.extend_from_slice(target);
                self.off.push(self.blob.len() as u64);
                self.slots[pos] = id;
                self.count += 1;
                return id;
            }
            if self.bytes_of(entry) == target {
                return entry;
            }
            pos = (pos + 1) & mask;
        }
    }
}

struct NodeAttrsCols {
    dict_blob: Vec<u8>,
    dict_off: Vec<u64>,
    nodes: Vec<u32>,
    names: Vec<u32>,
    tags: Vec<u8>,
    values: Vec<u64>,
}

struct EdgeAttrsCols {
    dict_blob: Vec<u8>,
    dict_off: Vec<u64>,
    pairs: Vec<u64>,
    etypes: Vec<u8>,
    names: Vec<u32>,
    tags: Vec<u8>,
    values: Vec<u64>,
}

struct NodeAttrsBuf {
    dict: DictBuilder,
    rows: Vec<(u32, u32, u8, u64)>,
}

impl NodeAttrsBuf {
    fn new() -> Self {
        Self { dict: DictBuilder::new(), rows: Vec::new() }
    }

    fn push_str(&mut self, node: u32, key: &str, val: &str) {
        let name_id = self.dict.intern(key);
        let val_id = self.dict.intern(val);
        self.rows.push((node, name_id, VAL_TAG_STRING, u64::from(val_id)));
    }

    fn push_i64(&mut self, node: u32, key: &str, val: i64) {
        let name_id = self.dict.intern(key);
        self.rows.push((node, name_id, VAL_TAG_INT, val.cast_unsigned()));
    }

    fn push_f64(&mut self, node: u32, key: &str, val: f64) {
        let name_id = self.dict.intern(key);
        self.rows.push((node, name_id, VAL_TAG_FLOAT, val.to_bits()));
    }

    fn finish(mut self) -> NodeAttrsCols {
        self.rows.sort_by_key(|r| (r.0, r.1));
        let mut deduped: Vec<(u32, u32, u8, u64)> = Vec::with_capacity(self.rows.len());
        for row in self.rows {
            if let Some(last) = deduped.last_mut()
                && last.0 == row.0
                && last.1 == row.1
            {
                *last = row;
            } else {
                deduped.push(row);
            }
        }
        let n = deduped.len();
        let mut nodes = Vec::with_capacity(n);
        let mut names = Vec::with_capacity(n);
        let mut tags = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        for (node, name, tag, val) in deduped {
            nodes.push(node);
            names.push(name);
            tags.push(tag);
            values.push(val);
        }
        NodeAttrsCols { dict_blob: self.dict.blob, dict_off: self.dict.off, nodes, names, tags, values }
    }
}

struct EdgeAttrsBuf {
    dict: DictBuilder,
    rows: Vec<(u64, u8, u32, u8, u64)>,
}

impl EdgeAttrsBuf {
    fn new() -> Self {
        Self { dict: DictBuilder::new(), rows: Vec::new() }
    }

    #[inline]
    const fn pair_key(src: u32, dst: u32) -> u64 {
        ((src as u64) << 32) | (dst as u64)
    }

    fn push_f64(&mut self, src: u32, dst: u32, etype: u8, key: &str, val: f64) {
        let name_id = self.dict.intern(key);
        self.rows.push((Self::pair_key(src, dst), etype, name_id, VAL_TAG_FLOAT, val.to_bits()));
    }

    fn push_bool(&mut self, src: u32, dst: u32, etype: u8, key: &str, val: bool) {
        let name_id = self.dict.intern(key);
        self.rows.push((Self::pair_key(src, dst), etype, name_id, VAL_TAG_BOOL, u64::from(val)));
    }

    fn finish(mut self) -> EdgeAttrsCols {
        self.rows.sort_by_key(|r| (r.0, r.1, r.2));
        let mut deduped: Vec<(u64, u8, u32, u8, u64)> = Vec::with_capacity(self.rows.len());
        for row in self.rows {
            if let Some(last) = deduped.last_mut()
                && last.0 == row.0
                && last.1 == row.1
                && last.2 == row.2
            {
                *last = row;
            } else {
                deduped.push(row);
            }
        }
        let n = deduped.len();
        let mut pairs = Vec::with_capacity(n);
        let mut etypes = Vec::with_capacity(n);
        let mut names = Vec::with_capacity(n);
        let mut tags = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        for (pair, et, name, tag, val) in deduped {
            pairs.push(pair);
            etypes.push(et);
            names.push(name);
            tags.push(tag);
            values.push(val);
        }
        EdgeAttrsCols { dict_blob: self.dict.blob, dict_off: self.dict.off, pairs, etypes, names, tags, values }
    }
}

struct GraphBuildInputs {
    keys: Vec<String>,
    names: Vec<String>,
    labels: Vec<u8>,
    hot_scores: Vec<f32>,
    raw_edges: Vec<(u32, u32, u8, f32)>,
    node_attrs: NodeAttrsBuf,
    edge_attrs: EdgeAttrsBuf,
    c_count: u32,
    n_count: u32,
    attr_count: u32,
    emit_cannot_link: bool,
}

/// Build an `RGRAPH01` binary snapshot in memory from entity resolution outputs.
///
/// # Errors
///
/// Returns an I/O error if serializing `RGRAPH01` sections into the output buffer fails.
pub fn build_rgraph01_bytes(
    dataset: &str,
    table: &RecordTable,
    model: &ModelSpec,
    clusters: &ClusterResult,
    golden_records: &[GoldenRecord],
    scored_pairs: &[ScoredPair],
) -> io::Result<(Vec<u8>, RgraphExportStats)> {
    let inputs = collect_in_memory_inputs(table, model, clusters, golden_records, scored_pairs, None)?;
    let mut out = Vec::new();
    let stats = write_rgraph01_to_writer(&mut out, dataset, inputs)?;
    Ok((out, stats))
}

/// Write an `RGRAPH01` binary snapshot atomically to `path` via streaming `BufWriter<File>`.
///
/// # Errors
///
/// Returns an I/O error if creating, writing, or atomically renaming the snapshot file fails.
#[cfg(not(target_family = "wasm"))]
pub fn write_rgraph01(
    path: &Path,
    dataset: &str,
    table: &RecordTable,
    model: &ModelSpec,
    clusters: &ClusterResult,
    golden_records: &[GoldenRecord],
    scored_pairs: &[ScoredPair],
) -> io::Result<RgraphExportStats> {
    write_rgraph01_with_entity_ids(path, dataset, table, model, clusters, golden_records, scored_pairs, None)
}

/// Write an `RGRAPH01` binary snapshot atomically, using persistent monotonic `cluster_entity_ids`
/// (when supplied) as `GoldenEntity` node keys so entity IDs stay stable across incremental refreshes.
///
/// # Errors
///
/// Returns an I/O error if creating, writing, or atomically renaming the snapshot file fails.
#[cfg(not(target_family = "wasm"))]
#[expect(
    clippy::too_many_arguments,
    reason = "RGRAPH01 export accepts resolution artifacts plus optional persistent IDs"
)]
pub fn write_rgraph01_with_entity_ids(
    path: &Path,
    dataset: &str,
    table: &RecordTable,
    model: &ModelSpec,
    clusters: &ClusterResult,
    golden_records: &[GoldenRecord],
    scored_pairs: &[ScoredPair],
    cluster_entity_ids: Option<&[u64]>,
) -> io::Result<RgraphExportStats> {
    let inputs = collect_in_memory_inputs(table, model, clusters, golden_records, scored_pairs, cluster_entity_ids)?;
    write_rgraph01_atomic(path, dataset, inputs)
}

/// Write an `RGRAPH01` binary snapshot directly from a disk-backed [`ExternalRecordStore`] +
/// [`ExternalResolutionOutput`] without materializing a full `RecordTable` or `Vec<GoldenRecord>`.
///
/// # Errors
///
/// Returns an I/O error if streaming golden records or writing the `RGRAPH01` file fails.
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
pub fn write_rgraph01_external(
    path: &Path,
    dataset: &str,
    store: &ExternalRecordStore,
    model: &ModelSpec,
    out: &ExternalResolutionOutput,
) -> io::Result<RgraphExportStats> {
    write_rgraph01_external_with_entity_ids(path, dataset, store, model, out, None)
}

/// Write an `RGRAPH01` binary snapshot from an external resolution run with optional persistent entity IDs.
///
/// # Errors
///
/// Returns an I/O error if streaming golden records or writing the `RGRAPH01` file fails.
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
#[expect(
    clippy::too_many_lines,
    reason = "external RGRAPH01 exporter streams GoldenEntity, SourceRecord, and Attribute nodes"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "RGRAPH01 node/record/cluster IDs and f32 hot scores fit in u32/f32"
)]
pub fn write_rgraph01_external_with_entity_ids(
    path: &Path,
    dataset: &str,
    store: &ExternalRecordStore,
    model: &ModelSpec,
    out: &ExternalResolutionOutput,
    cluster_entity_ids: Option<&[u64]>,
) -> io::Result<RgraphExportStats> {
    let c_count = u32::try_from(out.clusters.cluster_count())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "RGRAPH01 cluster_count exceeds u32::MAX"))?;
    let n_count = u32::try_from(store.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "RGRAPH01 record_count exceeds u32::MAX"))?;
    if u64::from(c_count) + u64::from(n_count) > u64::from(u32::MAX) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "RGRAPH01 total nodes (GoldenEntity + SourceRecord) exceed u32::MAX",
        ));
    }
    let mut keys: Vec<String> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut names: Vec<String> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut labels: Vec<u8> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut hot_scores: Vec<f32> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut node_attrs = NodeAttrsBuf::new();
    let mut edge_attrs = EdgeAttrsBuf::new();

    let display_col = model.display_column.as_deref().or_else(|| store.column_names().first().map(String::as_str));
    let disp_col_idx = display_col.and_then(|c| store.column_index(c));

    // 1. GoldenEntity nodes streamed one cluster at a time
    stream_golden_records(store, &out.clusters, &model.survivorship, |gr| {
        let cid = gr.cluster_id;
        let eid = cluster_entity_ids.and_then(|ids| ids.get(cid as usize).copied()).unwrap_or_else(|| u64::from(cid));
        keys.push(format!("{eid}"));
        let disp = display_col.and_then(|c| gr.fields.get(c)).cloned().unwrap_or_else(|| format!("Entity #{eid}"));
        names.push(disp);
        labels.push(LABEL_GOLDEN_ENTITY);
        hot_scores.push(gr.confidence);
        node_attrs.push_i64(cid, "cluster_size", i64::try_from(gr.member_count).unwrap_or(i64::MAX));
        node_attrs.push_f64(cid, "confidence", f64::from(gr.confidence));
        for (k, v) in &gr.fields {
            if !v.is_empty() {
                node_attrs.push_str(cid, k, v);
            }
        }
        Ok(())
    })?;

    // 2. SourceRecord nodes
    let rec_offset = keys.len() as u32;
    for r in 0..store.len() {
        let rid = RecordId(r as u32);
        let nid = rec_offset + r as u32;
        let src = store.source_name(store.source_id(rid));
        let ext_key = store.record_key(rid);
        keys.push(format!("{src}:{ext_key}"));
        let disp = disp_col_idx.map(|ci| store.raw(rid, ci)).filter(|s| !s.is_empty()).unwrap_or(ext_key);
        names.push(disp.to_string());
        labels.push(LABEL_SOURCE_RECORD);
        hot_scores.push(f32::NAN);
        node_attrs.push_str(nid, "source", src);
        node_attrs.push_str(nid, "record_key", ext_key);
    }

    // 3. Edges & Attribute nodes
    let mut raw_edges: Vec<(u32, u32, u8, f32)> = Vec::with_capacity(store.len());
    for r in 0..store.len() {
        let cid = out.clusters.record_to_cluster[r];
        let conf = out.clusters.cluster_confidence[cid as usize];
        let w = (1.05 - conf).clamp(0.05, 2.0);
        let u = rec_offset + r as u32;
        raw_edges.push((u, cid, ETYPE_RESOLVED_AS, w));
        edge_attrs.push_f64(u, cid, ETYPE_RESOLVED_AS, "confidence", f64::from(conf));
    }

    out.scored_pairs.for_each(|p| {
        if p.left == p.right {
            return Ok(());
        }
        let (lo_r, hi_r) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
        let u = rec_offset + lo_r;
        let v = rec_offset + hi_r;
        if p.vetoed {
            if model.rgraph_emit_cannot_link {
                raw_edges.push((u, v, ETYPE_CANNOT_LINK, 5.0));
                edge_attrs.push_bool(u, v, ETYPE_CANNOT_LINK, "vetoed", true);
                edge_attrs.push_f64(u, v, ETYPE_CANNOT_LINK, "match_weight", f64::from(p.weight));
            }
        } else if f64::from(p.probability) >= model.review_threshold {
            let w = (1.05 - p.probability).clamp(0.05, 5.0);
            raw_edges.push((u, v, ETYPE_POSSIBLE_MATCH, w));
            edge_attrs.push_f64(u, v, ETYPE_POSSIBLE_MATCH, "match_probability", f64::from(p.probability));
            edge_attrs.push_f64(u, v, ETYPE_POSSIBLE_MATCH, "match_weight", f64::from(p.weight));
        }
        Ok(())
    })?;

    let mut attr_node_map: HashMap<String, u32> = HashMap::new();
    let mut seen_attr_cols = HashSet::new();
    for col_name in &model.rgraph_attribute_columns {
        if !seen_attr_cols.insert(col_name.as_str()) {
            continue;
        }
        let Some(ci) = store.column_index(col_name) else {
            continue;
        };
        let norm_mode = model
            .comparisons
            .iter()
            .find(|c| &c.column == col_name)
            .map_or(crate::normalize::NormalizeMode::KzRuLat, |c| c.normalizer);
        for r in 0..store.len() {
            let raw = store.raw(RecordId(r as u32), ci);
            let norm = normalize_value_cow(raw, norm_mode);
            if norm.is_empty() {
                continue;
            }
            let attr_key = format!("{col_name}:{norm}");
            let attr_nid = if let Some(&nid) = attr_node_map.get(&attr_key) {
                nid
            } else {
                let nid = u32::try_from(keys.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "RGRAPH01 total node count exceeds u32::MAX")
                })?;
                keys.push(attr_key.clone());
                names.push(format!("{col_name}={raw}"));
                labels.push(LABEL_ATTRIBUTE);
                hot_scores.push(f32::NAN);
                attr_node_map.insert(attr_key, nid);
                nid
            };
            raw_edges.push((rec_offset + r as u32, attr_nid, ETYPE_HAS_ATTR, 1.0));
        }
    }

    let inputs = GraphBuildInputs {
        keys,
        names,
        labels,
        hot_scores,
        raw_edges,
        node_attrs,
        edge_attrs,
        c_count,
        n_count,
        attr_count: attr_node_map.len() as u32,
        emit_cannot_link: model.rgraph_emit_cannot_link,
    };
    write_rgraph01_atomic(path, dataset, inputs)
}

#[expect(clippy::too_many_lines, reason = "collects nodes, edges, and attributes for in-memory RGRAPH01 export")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "RGRAPH01 node/record/cluster IDs and f32 hot scores fit in u32/f32"
)]
fn collect_in_memory_inputs(
    table: &RecordTable,
    model: &ModelSpec,
    clusters: &ClusterResult,
    golden_records: &[GoldenRecord],
    scored_pairs: &[ScoredPair],
    cluster_entity_ids: Option<&[u64]>,
) -> io::Result<GraphBuildInputs> {
    let c_count = u32::try_from(clusters.cluster_count())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "RGRAPH01 cluster_count exceeds u32::MAX"))?;
    if !golden_records.is_empty() && golden_records.len() != clusters.cluster_count() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "golden_records length ({}) does not match cluster_count ({})",
                golden_records.len(),
                clusters.cluster_count()
            ),
        ));
    }

    let n_count = u32::try_from(table.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "RGRAPH01 record_count exceeds u32::MAX"))?;
    if u64::from(c_count) + u64::from(n_count) > u64::from(u32::MAX) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "RGRAPH01 total nodes (GoldenEntity + SourceRecord) exceed u32::MAX",
        ));
    }
    let mut keys: Vec<String> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut names: Vec<String> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut labels: Vec<u8> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut hot_scores: Vec<f32> = Vec::with_capacity(c_count as usize + n_count as usize);
    let mut node_attrs = NodeAttrsBuf::new();
    let mut edge_attrs = EdgeAttrsBuf::new();

    let display_col = model.display_column.as_deref().or_else(|| table.column_names().first().map(String::as_str));
    let disp_col_idx = display_col.and_then(|c| table.column_index(c));

    // 1. GoldenEntity nodes (node IDs 0..C)
    if golden_records.is_empty() {
        for cid in 0..clusters.cluster_count() {
            let cid_u32 = cid as u32;
            let eid = cluster_entity_ids.and_then(|ids| ids.get(cid).copied()).unwrap_or_else(|| u64::from(cid_u32));
            let members = clusters.members_of(crate::storage::ClusterId(cid_u32));
            let conf = clusters.cluster_confidence[cid];
            keys.push(format!("{eid}"));
            let disp = disp_col_idx
                .and_then(|ci| members.iter().map(|&r| table.get(r, ci)).find(|s| !s.is_empty()))
                .map_or_else(|| format!("Entity #{eid}"), str::to_string);
            names.push(disp);
            labels.push(LABEL_GOLDEN_ENTITY);
            hot_scores.push(conf);
            node_attrs.push_i64(cid_u32, "cluster_size", i64::try_from(members.len()).unwrap_or(i64::MAX));
            node_attrs.push_f64(cid_u32, "confidence", f64::from(conf));
        }
    } else {
        for (cid, gr) in golden_records.iter().enumerate() {
            let cid_u32 = cid as u32;
            let eid = cluster_entity_ids.and_then(|ids| ids.get(cid).copied()).unwrap_or_else(|| u64::from(cid_u32));
            keys.push(format!("{eid}"));
            let disp = display_col.and_then(|c| gr.fields.get(c)).cloned().unwrap_or_else(|| format!("Entity #{eid}"));
            names.push(disp);
            labels.push(LABEL_GOLDEN_ENTITY);
            hot_scores.push(gr.confidence);
            node_attrs.push_i64(cid_u32, "cluster_size", i64::try_from(gr.member_count).unwrap_or(i64::MAX));
            node_attrs.push_f64(cid_u32, "confidence", f64::from(gr.confidence));
            for (k, v) in &gr.fields {
                if !v.is_empty() {
                    node_attrs.push_str(cid_u32, k, v);
                }
            }
        }
    }

    // 2. SourceRecord nodes (node IDs C..C+N)
    let rec_offset = keys.len() as u32;
    for r in 0..table.len() {
        let rid = RecordId(r as u32);
        let nid = rec_offset + r as u32;
        let src = table.source_name(table.source_id(rid));
        let ext_key = table.record_key(rid);
        keys.push(format!("{src}:{ext_key}"));
        let disp = disp_col_idx.map(|ci| table.get(rid, ci)).filter(|s| !s.is_empty()).unwrap_or(ext_key);
        names.push(disp.to_string());
        labels.push(LABEL_SOURCE_RECORD);
        hot_scores.push(f32::NAN);
        node_attrs.push_str(nid, "source", src);
        node_attrs.push_str(nid, "record_key", ext_key);
    }

    // 3. Attribute nodes & Edges
    let mut attr_node_map: HashMap<String, u32> = HashMap::new();
    let mut raw_edges: Vec<(u32, u32, u8, f32)> = Vec::with_capacity(table.len() + scored_pairs.len());

    // RESOLVED_AS edges
    for r in 0..table.len() {
        let cid = clusters.record_to_cluster[r].0;
        let conf = clusters.cluster_confidence[cid as usize];
        let w = (1.05 - conf).clamp(0.05, 2.0);
        let u = rec_offset + r as u32;
        raw_edges.push((u, cid, ETYPE_RESOLVED_AS, w));
        edge_attrs.push_f64(u, cid, ETYPE_RESOLVED_AS, "confidence", f64::from(conf));
    }

    // POSSIBLE_MATCH and optional CANNOT_LINK edges
    for p in scored_pairs {
        if p.left == p.right {
            continue;
        }
        let (lo_r, hi_r) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
        let u = rec_offset + lo_r;
        let v = rec_offset + hi_r;
        if p.vetoed {
            if model.rgraph_emit_cannot_link {
                raw_edges.push((u, v, ETYPE_CANNOT_LINK, 5.0));
                edge_attrs.push_bool(u, v, ETYPE_CANNOT_LINK, "vetoed", true);
                edge_attrs.push_f64(u, v, ETYPE_CANNOT_LINK, "match_weight", f64::from(p.weight));
            }
        } else if f64::from(p.probability) >= model.review_threshold {
            let w = (1.05 - p.probability).clamp(0.05, 5.0);
            raw_edges.push((u, v, ETYPE_POSSIBLE_MATCH, w));
            edge_attrs.push_f64(u, v, ETYPE_POSSIBLE_MATCH, "match_probability", f64::from(p.probability));
            edge_attrs.push_f64(u, v, ETYPE_POSSIBLE_MATCH, "match_weight", f64::from(p.weight));
        }
    }

    // HAS_ATTR edges
    let mut seen_attr_cols = HashSet::new();
    for col_name in &model.rgraph_attribute_columns {
        if !seen_attr_cols.insert(col_name.as_str()) {
            continue;
        }
        let Some(ci) = table.column_index(col_name) else {
            continue;
        };
        let norm_mode = model
            .comparisons
            .iter()
            .find(|c| &c.column == col_name)
            .map_or(crate::normalize::NormalizeMode::KzRuLat, |c| c.normalizer);
        for r in 0..table.len() {
            let raw = table.get(RecordId(r as u32), ci);
            let norm = normalize_value_cow(raw, norm_mode);
            if norm.is_empty() {
                continue;
            }
            let attr_key = format!("{col_name}:{norm}");
            let attr_nid = if let Some(&nid) = attr_node_map.get(&attr_key) {
                nid
            } else {
                let nid = u32::try_from(keys.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "RGRAPH01 total node count exceeds u32::MAX")
                })?;
                keys.push(attr_key.clone());
                names.push(format!("{col_name}={raw}"));
                labels.push(LABEL_ATTRIBUTE);
                hot_scores.push(f32::NAN);
                attr_node_map.insert(attr_key, nid);
                nid
            };
            raw_edges.push((rec_offset + r as u32, attr_nid, ETYPE_HAS_ATTR, 1.0));
        }
    }

    Ok(GraphBuildInputs {
        keys,
        names,
        labels,
        hot_scores,
        raw_edges,
        node_attrs,
        edge_attrs,
        c_count,
        n_count,
        attr_count: attr_node_map.len() as u32,
        emit_cannot_link: model.rgraph_emit_cannot_link,
    })
}

#[cfg(not(target_family = "wasm"))]
fn write_rgraph01_atomic(path: &Path, dataset: &str, inputs: GraphBuildInputs) -> io::Result<RgraphExportStats> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name =
        format!(".{}.{}.{}.tmp", path.file_name().and_then(|s| s.to_str()).unwrap_or("graph"), std::process::id(), seq);
    let tmp_path = path.with_file_name(tmp_name);
    let write_res = (|| -> io::Result<RgraphExportStats> {
        let f = File::create(&tmp_path)?;
        let mut w = io::BufWriter::with_capacity(1 << 20, f);
        let stats = write_rgraph01_to_writer(&mut w, dataset, inputs)?;
        w.flush()?;
        Ok(stats)
    })();
    let stats = match write_res {
        Ok(s) => s,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    };
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(stats)
}

/// 2-pass flat CSR builder + streaming section writer (zero `Vec<Vec<...>>` and zero giant output `Vec<u8>`).
#[expect(clippy::too_many_lines, reason = "2-pass CSR builder and streaming RGRAPH01 section serializer")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "RGRAPH01 header/directory counts, alignment padding, and CSR node indices fit in u32/usize"
)]
fn write_rgraph01_to_writer<W: Write>(
    w: &mut W,
    dataset: &str,
    inputs: GraphBuildInputs,
) -> io::Result<RgraphExportStats> {
    let GraphBuildInputs {
        keys,
        names,
        labels,
        hot_scores,
        raw_edges,
        node_attrs,
        edge_attrs,
        c_count,
        n_count,
        attr_count,
        emit_cannot_link,
    } = inputs;

    let node_count = keys.len();
    let edge_count = raw_edges.len() as u64;
    let arc_count = raw_edges.len().saturating_mul(2);
    let use_u64_csr = arc_count > u32::MAX as usize;

    // Pass 1: count degrees per node into flat `node_degree`
    let mut node_degree: Vec<u32> = vec![0u32; node_count];
    let mut min_explicit_weight = f64::INFINITY;
    for &(u, v, _et, weight) in &raw_edges {
        let wf = if weight.is_finite() && weight > 0.0 { weight } else { 1.0 };
        min_explicit_weight = min_explicit_weight.min(f64::from(wf));
        node_degree[u as usize] += 1;
        node_degree[v as usize] += 1;
    }

    // Build flat prefix sums + node_penalty
    let alpha = 0.5_f64;
    let mut csr_off_u32: Vec<u32> = if use_u64_csr { Vec::new() } else { Vec::with_capacity(node_count + 1) };
    let mut csr_off_u64: Vec<u64> = if use_u64_csr { Vec::with_capacity(node_count + 1) } else { Vec::new() };
    let mut write_cursor: Vec<usize> = Vec::with_capacity(node_count);
    let mut node_penalty: Vec<f32> = Vec::with_capacity(node_count);

    let mut running = 0usize;
    if use_u64_csr {
        csr_off_u64.push(0);
    } else {
        csr_off_u32.push(0);
    }
    for (nid, &deg) in node_degree.iter().enumerate() {
        write_cursor.push(running);
        running += deg as usize;
        let pen = if labels[nid] == LABEL_ATTRIBUTE { (alpha * (1.0 + f64::from(deg)).ln()) as f32 } else { 0.0 };
        node_penalty.push(pen);
        if use_u64_csr {
            csr_off_u64.push(running as u64);
        } else {
            csr_off_u32.push(running as u32);
        }
    }

    // Pass 2: scatter arcs directly into flat CSR buffers
    let mut csr_adj: Vec<u32> = vec![0u32; arc_count];
    let mut csr_etype: Vec<u8> = vec![0u8; arc_count];
    let mut csr_weights: Vec<f32> = vec![0.0f32; arc_count];
    for &(u, v, et, weight) in &raw_edges {
        let wf = if weight.is_finite() && weight > 0.0 { weight } else { 1.0 };
        let pu = write_cursor[u as usize];
        write_cursor[u as usize] = pu + 1;
        csr_etype[pu] = et | FORWARD_BIT;
        csr_adj[pu] = v;
        csr_weights[pu] = wf;

        let pv = write_cursor[v as usize];
        write_cursor[v as usize] = pv + 1;
        csr_etype[pv] = et;
        csr_adj[pv] = u;
        csr_weights[pv] = wf;
    }
    drop(raw_edges);
    drop(write_cursor);

    // Sort each node's slice `(etype_code, target)` ascending in-place
    let mut row_scratch: Vec<(u8, u32, f32)> = Vec::new();
    let mut row_start = 0usize;
    for &deg in &node_degree {
        let len = deg as usize;
        if len > 1 {
            row_scratch.clear();
            for k in row_start..row_start + len {
                row_scratch.push((csr_etype[k], csr_adj[k], csr_weights[k]));
            }
            row_scratch.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (offset, &(et, adj, wt)) in row_scratch.iter().enumerate() {
                csr_etype[row_start + offset] = et;
                csr_adj[row_start + offset] = adj;
                csr_weights[row_start + offset] = wt;
            }
        }
        row_start += len;
    }
    drop(row_scratch);

    // 5. Build Key & Name sections + sorted `(fnv1a_64(key), node_id)` index
    let mut key_blob = Vec::new();
    let mut key_off = Vec::with_capacity(node_count + 1);
    key_off.push(0u64);
    let mut key_pairs: Vec<(u64, u32)> = Vec::with_capacity(node_count);
    for (i, k) in keys.iter().enumerate() {
        key_blob.extend_from_slice(k.as_bytes());
        key_off.push(key_blob.len() as u64);
        key_pairs.push((fnv1a_64(k.as_bytes()), i as u32));
    }
    drop(keys);
    key_pairs.sort_unstable();
    let key_hashes: Vec<u64> = key_pairs.iter().map(|&(h, _)| h).collect();
    let key_nodes: Vec<u32> = key_pairs.iter().map(|&(_, id)| id).collect();
    drop(key_pairs);

    let mut name_blob = Vec::new();
    let mut name_off = Vec::with_capacity(node_count + 1);
    name_off.push(0u64);
    for nm in &names {
        name_blob.extend_from_slice(nm.as_bytes());
        name_off.push(name_blob.len() as u64);
    }
    drop(names);

    // 6. Finalize NodeAttrs (15..20) and EdgeAttrs (21..27)
    let na = node_attrs.finish();
    let ea = edge_attrs.finish();

    // 7. Encode RGRAPH01 SchemaBlob + native MetadataJson (28) + compressed LabelIndex (35)
    let _ = min_explicit_weight;
    let schema_bytes = encode_rgraph_schema(alpha, emit_cannot_link);
    let label_index_bytes = encode_rgraph_label_index(&labels);
    let metadata_json = serde_json::json!({
        "generator": "rmatch",
        "generator_version": env!("CARGO_PKG_VERSION"),
        "dataset": dataset,
        "golden_entities": c_count,
        "source_records": n_count,
        "attribute_nodes": attr_count,
        "emit_cannot_link": emit_cannot_link,
    });
    let metadata_bytes =
        serde_json::to_vec(&metadata_json).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let node_count_u32 = u32::try_from(node_count)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "RGRAPH01 total node count exceeds u32::MAX"))?;

    let csr_off_sec = if use_u64_csr {
        RgraphSec::from_slice(2, &csr_off_u64, false)
    } else {
        RgraphSec::from_slice(2, &csr_off_u32, false)
    };
    let mut sections: Vec<RgraphSec<'_>> = vec![
        RgraphSec::from_slice(1, &schema_bytes, false),
        csr_off_sec,
        RgraphSec::from_slice(3, &csr_adj, false),
        RgraphSec::from_slice(4, &csr_etype, false),
        RgraphSec::from_slice(5, &csr_weights, false),
        RgraphSec::from_slice(6, &node_degree, false),
        RgraphSec::from_slice(7, &labels, false),
        RgraphSec::from_slice(8, &node_penalty, false),
        RgraphSec::from_slice(9, &key_blob, false),
        RgraphSec::from_slice(10, &key_off, false),
        RgraphSec::from_slice(11, &key_hashes, false),
        RgraphSec::from_slice(12, &key_nodes, false),
        RgraphSec::from_slice(13, &name_blob, false),
        RgraphSec::from_slice(14, &name_off, false),
        // Populated NodeAttrs (15..20)
        RgraphSec::from_slice(15, &na.dict_blob, false),
        RgraphSec::from_slice(16, &na.dict_off, false),
        RgraphSec::from_slice(17, &na.nodes, false),
        RgraphSec::from_slice(18, &na.names, false),
        RgraphSec::from_slice(19, &na.tags, false),
        RgraphSec::from_slice(20, &na.values, false),
        // Populated EdgeAttrs (21..27)
        RgraphSec::from_slice(21, &ea.dict_blob, false),
        RgraphSec::from_slice(22, &ea.dict_off, false),
        RgraphSec::from_slice(23, &ea.pairs, false),
        RgraphSec::from_slice(24, &ea.etypes, false),
        RgraphSec::from_slice(25, &ea.names, false),
        RgraphSec::from_slice(26, &ea.tags, false),
        RgraphSec::from_slice(27, &ea.values, false),
        // Native RGRAPH01 optional MetadataJson (28), NodeHotScores (32), LabelIndex (35)
        RgraphSec::from_slice(28, &metadata_bytes, true),
        RgraphSec::from_slice(32, &hot_scores, true),
    ];
    if !label_index_bytes.is_empty() {
        sections.push(RgraphSec::from_slice(35, &label_index_bytes, true));
    }

    let dataset_bytes = dataset.as_bytes();
    let header_end = align_up((HEADER_FIXED_BYTES + dataset_bytes.len()) as u64, 8) as usize;
    let dir_end = header_end + sections.len() * DIR_ENTRY_BYTES;
    let meta_end = (dir_end + 8) as u64;

    let mut cursor = align_up(meta_end, SECTION_ALIGN);
    let mut entries = Vec::with_capacity(sections.len());
    for sec in &sections {
        let offset = cursor;
        let checksum = u64::from(crc32c(sec.bytes));
        let flags = if sec.optional { SECTION_OPTIONAL } else { 0 };
        entries.push((sec.kind, sec.elem_size, offset, sec.elem_len, checksum, flags));
        cursor = align_up(offset + sec.bytes.len() as u64, SECTION_ALIGN);
    }

    let created_at = now_unix();
    let header_flags = COMPAT_FLAG_SORTED_CSR | COMPAT_FLAG_CHECKSUM_CRC32C;
    let mut hdr = Vec::with_capacity(dir_end + 8);
    hdr.extend_from_slice(RGRAPH_MAGIC);
    hdr.extend_from_slice(&RGRAPH_FORMAT_VERSION.to_le_bytes());
    hdr.extend_from_slice(&header_flags.to_le_bytes());
    hdr.extend_from_slice(&node_count_u32.to_le_bytes());
    hdr.extend_from_slice(&edge_count.to_le_bytes());
    hdr.extend_from_slice(&created_at.to_le_bytes());
    hdr.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&(dataset_bytes.len() as u32).to_le_bytes());
    hdr.extend_from_slice(dataset_bytes);
    hdr.resize(header_end, 0);

    for &(kind, elem_size, offset, elem_len, checksum, flags) in &entries {
        hdr.extend_from_slice(&kind.to_le_bytes());
        hdr.extend_from_slice(&elem_size.to_le_bytes());
        hdr.extend_from_slice(&offset.to_le_bytes());
        hdr.extend_from_slice(&elem_len.to_le_bytes());
        hdr.extend_from_slice(&checksum.to_le_bytes());
        hdr.extend_from_slice(&flags.to_le_bytes());
    }
    let hdr_crc = u64::from(crc32c(&hdr));
    hdr.extend_from_slice(&hdr_crc.to_le_bytes());

    // Stream header and sections directly to writer `w` without allocating a giant full-file Vec!
    w.write_all(&hdr)?;
    let mut written = hdr.len() as u64;
    for (sec, &(_, _, offset, _, _, _)) in sections.iter().zip(&entries) {
        if offset > written {
            write_zeros(w, (offset - written) as usize)?;
            written = offset;
        }
        w.write_all(sec.bytes)?;
        written += sec.bytes.len() as u64;
    }
    if cursor > written {
        write_zeros(w, (cursor - written) as usize)?;
        written = cursor;
    }

    let stats = RgraphExportStats {
        nodes: node_count as u32,
        edges: edge_count,
        golden_entities: c_count,
        source_records: n_count,
        attribute_nodes: attr_count,
        bytes_written: written,
    };
    Ok(stats)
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

#[expect(clippy::cast_possible_truncation, reason = "RGRAPH01 schema table counts fit in u32")]
fn encode_rgraph_schema(alpha: f64, emit_cannot_link: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&1u32.to_le_bytes()); // schema version 1
    out.extend_from_slice(&alpha.to_le_bytes()); // degree_penalty_alpha
    out.extend_from_slice(&1e-6_f64.to_le_bytes()); // tie_break_eps

    // 3 Labels: GoldenEntity (1), SourceRecord (2), Attribute (3, penalized)
    let labels = [
        (LABEL_GOLDEN_ENTITY, false, "GoldenEntity"),
        (LABEL_SOURCE_RECORD, false, "SourceRecord"),
        (LABEL_ATTRIBUTE, true, "Attribute"),
    ];
    out.extend_from_slice(&(labels.len() as u32).to_le_bytes());
    for (id, pen, name) in labels {
        out.push(id);
        out.push(u8::from(pen));
        write_len_str(&mut out, name);
    }

    // 3 or 4 Edge types: RESOLVED_AS (0), POSSIBLE_MATCH (1), HAS_ATTR (2), optional CANNOT_LINK (3)
    let mut edge_types: Vec<(u8, bool, f64, &str)> = vec![
        (ETYPE_RESOLVED_AS, true, 0.5_f64, "RESOLVED_AS"),
        (ETYPE_POSSIBLE_MATCH, false, 1.0_f64, "POSSIBLE_MATCH"),
        (ETYPE_HAS_ATTR, true, 1.0_f64, "HAS_ATTR"),
    ];
    if emit_cannot_link {
        edge_types.push((ETYPE_CANNOT_LINK, false, 5.0_f64, "CANNOT_LINK"));
    }
    out.extend_from_slice(&(edge_types.len() as u32).to_le_bytes());
    for (id, directed, weight, name) in edge_types {
        out.push(id);
        out.push(u8::from(directed)); // bit 0 = directed, upper bits = EndpointPenalty::LabelDefault (0)
        out.extend_from_slice(&weight.to_le_bytes());
        out.push(0u8); // has_reverse_weight = false
        write_len_str(&mut out, name);
    }

    // 1 Profile: "default" (allowed_types = 0b111 excludes CANNOT_LINK from shortest-path traversal by default)
    out.extend_from_slice(&1u32.to_le_bytes());
    write_len_str(&mut out, "default");
    out.extend_from_slice(&0b111u64.to_le_bytes()); // allowed_types mask
    out.push(0u8); // Direction::Undirected
    out.extend_from_slice(&50_000u32.to_le_bytes()); // hub_threshold
    out.push(7u8); // max_hops
    out.extend_from_slice(&20.0_f64.to_le_bytes()); // default_cost_cap
    out.push(1u8); // exempt_endpoints = true
    out.extend_from_slice(&0u32.to_le_bytes()); // mass_limits len = 0
    out
}

/// Encode an `RGRAPH01` `SectionKind::LabelIndex` (section 35) binary payload matching
/// `rgraph-core::label_index::LabelIndex::build` (Array / Bitset / Run 16-bit chunks).
#[expect(
    clippy::too_many_lines,
    reason = "Roaring/bitpacked LabelIndex encoder packs dense and sparse container runs per label"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Roaring chunk indices/elements and label index counts fit in u16/u32"
)]
fn encode_rgraph_label_index(labels: &[u8]) -> Vec<u8> {
    const INDEX_VERSION: u32 = 1;
    const HEADER_BYTES: usize = 8;
    const LABEL_ENTRY_BYTES: usize = 16;
    const CHUNK_HEADER_BYTES: usize = 12;
    const BITSET_WORDS: usize = 1024;
    const BITSET_BYTES: usize = BITSET_WORDS * 8;
    const CONTAINER_ARRAY: u8 = 1;
    const CONTAINER_BITSET: u8 = 2;
    const CONTAINER_RUN: u8 = 3;
    type EncodedChunk = (u16, u8, u16, Vec<u8>);

    if labels.is_empty() {
        return Vec::new();
    }
    let num_labels = (labels.iter().copied().max().unwrap_or(0) as usize) + 1;
    let mut active_key: Vec<Option<u16>> = vec![None; num_labels];
    let mut active_lows: Vec<Vec<u16>> = (0..num_labels).map(|_| Vec::new()).collect();
    let mut label_chunks: Vec<Vec<EncodedChunk>> = (0..num_labels).map(|_| Vec::new()).collect();
    let mut cardinalities: Vec<u32> = vec![0; num_labels];

    let encode_chunk = |lows: &[u16]| -> (u8, u16, Vec<u8>) {
        let card = lows.len();
        let mut num_runs = 1usize;
        for w in lows.windows(2) {
            if u32::from(w[0]) + 1 != u32::from(w[1]) {
                num_runs += 1;
            }
        }
        let array_bytes = card * 2;
        let run_bytes = num_runs * 4;
        if run_bytes < array_bytes && run_bytes < BITSET_BYTES {
            let mut payload = Vec::with_capacity(run_bytes);
            let mut start = lows[0];
            let mut prev = lows[0];
            for &v in &lows[1..] {
                if u32::from(prev) + 1 == u32::from(v) {
                    prev = v;
                } else {
                    payload.extend_from_slice(&start.to_le_bytes());
                    payload.extend_from_slice(&(prev - start).to_le_bytes());
                    start = v;
                    prev = v;
                }
            }
            payload.extend_from_slice(&start.to_le_bytes());
            payload.extend_from_slice(&(prev - start).to_le_bytes());
            (CONTAINER_RUN, (num_runs - 1) as u16, payload)
        } else if array_bytes <= BITSET_BYTES {
            let mut payload = Vec::with_capacity(array_bytes);
            for &v in lows {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            (CONTAINER_ARRAY, (card - 1) as u16, payload)
        } else {
            let mut words = [0u64; BITSET_WORDS];
            for &v in lows {
                words[(v >> 6) as usize] |= 1u64 << (v & 63);
            }
            let mut payload = Vec::with_capacity(BITSET_BYTES);
            for w in words {
                payload.extend_from_slice(&w.to_le_bytes());
            }
            (CONTAINER_BITSET, (card - 1) as u16, payload)
        }
    };

    for (idx, &lbl) in labels.iter().enumerate() {
        let l = lbl as usize;
        let nid = idx as u32;
        let hi = (nid >> 16) as u16;
        let lo = (nid & 0xFFFF) as u16;
        cardinalities[l] = cardinalities[l].saturating_add(1);
        match active_key[l] {
            Some(cur) if cur == hi => active_lows[l].push(lo),
            Some(prev) => {
                let (kind, param, payload) = encode_chunk(&active_lows[l]);
                label_chunks[l].push((prev, kind, param, payload));
                active_lows[l].clear();
                active_lows[l].push(lo);
                active_key[l] = Some(hi);
            }
            None => {
                active_lows[l].push(lo);
                active_key[l] = Some(hi);
            }
        }
    }
    for l in 0..num_labels {
        if let Some(prev) = active_key[l]
            && !active_lows[l].is_empty()
        {
            let (kind, param, payload) = encode_chunk(&active_lows[l]);
            label_chunks[l].push((prev, kind, param, payload));
            active_lows[l].clear();
        }
    }

    let dir_end = HEADER_BYTES + num_labels * LABEL_ENTRY_BYTES;
    let mut out = Vec::with_capacity(dir_end + 128);
    out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
    out.extend_from_slice(&(num_labels as u32).to_le_bytes());
    out.resize(dir_end, 0);

    for l in 0..num_labels {
        let chunks = &label_chunks[l];
        let card = cardinalities[l];
        let num_chunks = chunks.len() as u32;
        let chunks_offset = if chunks.is_empty() {
            0u64
        } else {
            let pad = (8 - (out.len() % 8)) % 8;
            out.resize(out.len() + pad, 0);
            out.len() as u64
        };
        let entry_base = HEADER_BYTES + l * LABEL_ENTRY_BYTES;
        out[entry_base..entry_base + 4].copy_from_slice(&card.to_le_bytes());
        out[entry_base + 4..entry_base + 8].copy_from_slice(&num_chunks.to_le_bytes());
        out[entry_base + 8..entry_base + 16].copy_from_slice(&chunks_offset.to_le_bytes());

        if chunks.is_empty() {
            continue;
        }
        let block_start = out.len();
        out.resize(block_start + chunks.len() * CHUNK_HEADER_BYTES, 0);
        for (ci, (key, kind, param, payload)) in chunks.iter().enumerate() {
            let align = if *kind == CONTAINER_BITSET { 8 } else { 2 };
            let rem = out.len() % align;
            if rem != 0 {
                out.resize(out.len() + (align - rem), 0);
            }
            let rel_off = (out.len() - block_start) as u32;
            let ch_base = block_start + ci * CHUNK_HEADER_BYTES;
            out[ch_base..ch_base + 2].copy_from_slice(&key.to_le_bytes());
            out[ch_base + 2] = *kind;
            out[ch_base + 3] = 0;
            out[ch_base + 4..ch_base + 6].copy_from_slice(&param.to_le_bytes());
            out[ch_base + 6..ch_base + 8].copy_from_slice(&0u16.to_le_bytes());
            out[ch_base + 8..ch_base + 12].copy_from_slice(&rel_off.to_le_bytes());
            out.extend_from_slice(payload);
        }
    }
    out
}

#[expect(clippy::cast_possible_truncation, reason = "RGRAPH01 schema string length fits in u32")]
fn write_len_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct RgraphSec<'a> {
    kind: u32,
    elem_size: u32,
    elem_len: u64,
    bytes: &'a [u8],
    optional: bool,
}

impl<'a> RgraphSec<'a> {
    fn from_slice<T: Pod>(kind: u32, slice: &'a [T], optional: bool) -> Self {
        Self {
            kind,
            elem_size: u32::try_from(std::mem::size_of::<T>()).unwrap_or(u32::MAX),
            elem_len: slice.len() as u64,
            bytes: as_bytes(slice),
            optional,
        }
    }
}

const fn align_up(v: u64, align: u64) -> u64 {
    (v + (align - 1)) & !(align - 1)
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
    use crate::pipeline::{RunOptions, generate_synthetic_kz_dataset, run_resolution};

    #[test]
    fn rgraph_export_handles_empty_golden_records_without_panic_or_corruption() {
        let (table, _) = generate_synthetic_kz_dataset(20, 7);
        let model = ModelSpec::default_person_kz();
        let res = run_resolution(&table, &model, &RunOptions { build_golden: false, ..RunOptions::default() }).unwrap();
        assert_eq!(res.golden_records.len(), 0);
        let (bytes, stats) =
            build_rgraph01_bytes("no_golden", &table, &model, &res.clusters, &[], &res.scored_pairs).unwrap();
        assert_eq!(&bytes[0..8], b"RGRAPH01");
        assert_eq!(stats.golden_entities as usize, res.clusters.cluster_count());
        assert_eq!(stats.source_records as usize, table.len());
    }

    #[test]
    fn rgraph_export_populates_node_attrs_edge_attrs_cannot_link_metadata_and_label_index() {
        let (table, _) = generate_synthetic_kz_dataset(80, 11);
        let mut model = ModelSpec::default_person_kz();
        model.rgraph_emit_cannot_link = true;
        let res = run_resolution(&table, &model, &RunOptions { build_golden: true, ..RunOptions::default() }).unwrap();
        let (bytes, stats) =
            build_rgraph01_bytes("rich_graph", &table, &model, &res.clusters, &res.golden_records, &res.scored_pairs)
                .unwrap();
        assert_eq!(&bytes[0..8], b"RGRAPH01");
        assert_eq!(stats.bytes_written, bytes.len() as u64);
        // Verify MetadataJson (28), LabelIndex (35), and non-empty NodeAttrs (17) & EdgeAttrs (23) exist
        let sec_count = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
        let ds_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        let dir_start = usize::try_from(align_up((HEADER_FIXED_BYTES + ds_len) as u64, 8)).unwrap();
        let mut found_metadata = false;
        let mut found_label_index = false;
        let mut node_attr_rows = 0u64;
        let mut edge_attr_rows = 0u64;
        for i in 0..sec_count {
            let off = dir_start + i * DIR_ENTRY_BYTES;
            let kind = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            let elem_len = u64::from_le_bytes(bytes[off + 16..off + 24].try_into().unwrap());
            if kind == 28 {
                found_metadata = elem_len > 0;
            } else if kind == 35 {
                found_label_index = elem_len > 0;
            } else if kind == 17 {
                node_attr_rows = elem_len;
            } else if kind == 23 {
                edge_attr_rows = elem_len;
            }
        }
        assert!(found_metadata, "MetadataJson (sec 28) must be emitted");
        assert!(found_label_index, "LabelIndex (sec 35) must be emitted");
        assert!(node_attr_rows >= u64::from(stats.golden_entities) * 2, "NodeAttrs must be populated");
        assert!(edge_attr_rows >= u64::from(stats.source_records), "EdgeAttrs must be populated");
    }
}
