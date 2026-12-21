//! Incremental / delta cluster reconciliation and persistent entity IDs.
//!
//! Reconciles a newly computed clustering against a previous [`RmatchIndex`] snapshot using
//! deterministic 1-to-1 primary ID claiming (`(overlap DESC, old_pid ASC, old_cid ASC, new_cid ASC)`),
//! bounded-RAM 1-bit claim/presence bitsets (`prev.cluster_count() / 8` bytes), and structured
//! `NEW` / `UNCHANGED` / `MERGE` / `SPLIT` lifecycle events.

use std::collections::BTreeMap;
use std::io::{self, Write};

use serde::{Deserialize, Serialize};

use crate::cluster::ClusterResult;
use crate::hash::{FastMap, FastSet};
use crate::index::RmatchIndex;
use crate::storage::{ClusterId, RecordId, RecordTable};

/// Lifecycle classification for a reconciled entity cluster event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DeltaEventKind {
    New,
    Unchanged,
    Merge,
    Split,
}

/// Structured lifecycle event emitted during incremental cluster reconciliation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaEvent {
    pub kind: DeltaEventKind,
    pub entity_id: u64,
    pub cluster_id: Option<u32>,
    pub previous_entity_ids: Vec<u64>,
    pub resulting_entity_ids: Vec<u64>,
    pub member_count: u32,
    pub added_members: u32,
    pub removed_members: u32,
}

/// Aggregate counters for an incremental cluster reconciliation run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaSummary {
    pub total_clusters: u64,
    pub new_entities: u64,
    pub unchanged_entities: u64,
    pub merged_entities: u64,
    pub split_entities: u64,
    pub retired_entities: u64,
    pub next_entity_id: u64,
}

/// Complete output of [`reconcile_clusters`]: persistent entity IDs per new cluster,
/// the next monotonic entity ID watermark, lifecycle events, and aggregate summary.
#[derive(Debug, Clone)]
pub struct DeltaReconciliation {
    pub cluster_entity_ids: Vec<u64>,
    pub next_entity_id: u64,
    pub events: Vec<DeltaEvent>,
    pub summary: DeltaSummary,
}

/// Serialize `events` as newline-delimited JSON (JSONL), one [`DeltaEvent`] object per line.
///
/// # Errors
///
/// Returns an I/O error if JSON serialization or writing fails (preserving the underlying
/// [`io::ErrorKind`] on writer failures).
pub fn write_delta_events_jsonl<W: Write>(events: &[DeltaEvent], writer: &mut W) -> io::Result<()> {
    for event in events {
        serde_json::to_writer(&mut *writer, event).map_err(io::Error::from)?;
        writer.write_all(b"\n")?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct OverlapClaim {
    new_cid: u32,
    old_cid: u32,
    old_pid: u64,
    overlap: u32,
}

struct NewClusterInfo {
    member_count: u32,
    new_only_count: u32,
    /// `(old_cid, old_pid, overlap_count)` entries for this new cluster.
    overlaps: Vec<(u32, u64, u32)>,
}

#[inline]
fn bit_is_set(bits: &[u64], idx: usize) -> bool {
    bits.get(idx >> 6).is_some_and(|&w| (w & (1u64 << (idx & 63))) != 0)
}

#[inline]
fn set_bit(bits: &mut [u64], idx: usize) {
    if let Some(w) = bits.get_mut(idx >> 6) {
        *w |= 1u64 << (idx & 63);
    }
}

/// Resolve the persistent entity ID for `old_cid`, using collision-free fallback IDs strictly above
/// `max(ids)` whenever `prev_cluster_entity_ids` is truncated (`ids.len() < prev.cluster_count()`).
#[inline]
fn old_pid_of(prev_cluster_entity_ids: Option<&[u64]>, fallback_base: u64, old_cid: u32) -> u64 {
    match prev_cluster_entity_ids {
        Some(ids) => ids.get(old_cid as usize).copied().unwrap_or_else(|| {
            let offset = (old_cid as usize).saturating_sub(ids.len()) as u64;
            fallback_base.saturating_add(offset)
        }),
        None => u64::from(old_cid),
    }
}

/// Reconcile a newly computed [`ClusterResult`] against a previous [`RmatchIndex`] snapshot,
/// preserving persistent entity IDs across refreshes and emitting structured lifecycle events.
///
/// - If `prev_cluster_entity_ids` is `None`, previous clusters default to `old_cid as u64`.
/// - If `prev_next_entity_id` is `None`, new IDs start at `max(prev_id + 1, prev.cluster_count())`.
/// - `record_lookup` yields `(source_name, record_key)` for each [`RecordId`] in `new_clusters`,
///   allowing seamless use with both in-memory [`RecordTable`] and disk-backed stores.
/// - Set `emit_unchanged_events = false` on large refreshes to emit only `NEW` / `MERGE` / `SPLIT`
///   events while still tracking `summary.unchanged_entities`.
#[must_use]
#[expect(clippy::cast_possible_truncation, reason = "cluster_count is bounded by u32 ClusterId capacity")]
pub fn reconcile_clusters<'a, F>(
    prev: &RmatchIndex,
    prev_cluster_entity_ids: Option<&[u64]>,
    prev_next_entity_id: Option<u64>,
    new_clusters: &ClusterResult,
    record_lookup: F,
    emit_unchanged_events: bool,
) -> DeltaReconciliation
where
    F: Fn(RecordId) -> (&'a str, &'a str),
{
    let iter =
        (0..new_clusters.cluster_count()).map(|cid| new_clusters.members_of(ClusterId(cid as u32)).iter().copied());
    reconcile_clusters_from_iter(
        prev,
        prev_cluster_entity_ids,
        prev_next_entity_id,
        iter,
        record_lookup,
        emit_unchanged_events,
    )
}

/// Convenience wrapper around [`reconcile_clusters`] backed directly by a [`RecordTable`].
#[must_use]
pub fn reconcile_clusters_with_table(
    prev: &RmatchIndex,
    prev_cluster_entity_ids: Option<&[u64]>,
    prev_next_entity_id: Option<u64>,
    new_clusters: &ClusterResult,
    table: &RecordTable,
    emit_unchanged_events: bool,
) -> DeltaReconciliation {
    reconcile_clusters(
        prev,
        prev_cluster_entity_ids,
        prev_next_entity_id,
        new_clusters,
        |rid| (table.source_name(table.source_id(rid)), table.record_key(rid)),
        emit_unchanged_events,
    )
}

/// Streaming-friendly cluster reconciler accepting any iterator of clusters (each yielding member
/// [`RecordId`]s). Works seamlessly for both in-memory [`ClusterResult`] and external-memory
/// disk-backed cluster representations.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "delta reconciliation performs overlap tally, deterministic 1-to-1 claim, and lifecycle classification"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "cluster and member counts are bounded by u32 ClusterId/RecordId capacity"
)]
pub fn reconcile_clusters_from_iter<'a, I, S, F>(
    prev: &RmatchIndex,
    prev_cluster_entity_ids: Option<&[u64]>,
    prev_next_entity_id: Option<u64>,
    new_clusters: I,
    record_lookup: F,
    emit_unchanged_events: bool,
) -> DeltaReconciliation
where
    I: IntoIterator<Item = S>,
    S: IntoIterator<Item = RecordId>,
    F: Fn(RecordId) -> (&'a str, &'a str),
{
    let prev_cluster_count = prev.cluster_count();
    let (fallback_base, min_next_from_prev) = match prev_cluster_entity_ids {
        Some(ids) => {
            let base = ids.iter().copied().max().map_or(0, |m| m.saturating_add(1));
            let missing = prev_cluster_count.saturating_sub(ids.len()) as u64;
            (base, base.saturating_add(missing).max(prev_cluster_count as u64))
        }
        None => (0, prev_cluster_count as u64),
    };
    let mut next_entity_id = prev_next_entity_id.map_or(min_next_from_prev, |n| n.max(min_next_from_prev));

    // Bounded-RAM 1-bit bitsets over dense `old_cid` (`prev_cluster_count / 8` bytes).
    let bitset_words = prev_cluster_count.div_ceil(64);
    let mut seen_old = vec![0u64; bitset_words];
    let mut claimed_old = vec![0u64; bitset_words];

    let mut new_infos: Vec<NewClusterInfo> = Vec::new();
    let mut claims: Vec<OverlapClaim> = Vec::new();
    let mut old_to_new: FastMap<u32, Vec<(u32, u32)>> = FastMap::default();
    let mut old_prev_sizes: FastMap<u32, u32> = FastMap::default();
    let mut overlap_scratch: BTreeMap<u32, u32> = BTreeMap::new();
    let mut seen_old_rids: FastSet<u32> = FastSet::default();

    for (nc_idx, members) in new_clusters.into_iter().enumerate() {
        overlap_scratch.clear();
        seen_old_rids.clear();
        let nc = nc_idx as u32;
        let mut member_count = 0u32;
        let mut new_only_count = 0u32;

        for rid in members {
            member_count = member_count.saturating_add(1);
            let (source_name, record_key) = record_lookup(rid);
            if let Some(old_rid) = prev.resolve_source_key(source_name, record_key)
                && let Some((old_cid, old_size)) = prev.record_cluster_info(old_rid)
            {
                if seen_old_rids.insert(old_rid.0) {
                    let entry = overlap_scratch.entry(old_cid).or_insert(0);
                    *entry = entry.saturating_add(1);
                    old_prev_sizes.entry(old_cid).or_insert(old_size);
                } else {
                    new_only_count = new_only_count.saturating_add(1);
                }
            } else {
                new_only_count = new_only_count.saturating_add(1);
            }
        }

        let mut overlaps = Vec::with_capacity(overlap_scratch.len());
        for (&old_cid, &overlap) in &overlap_scratch {
            set_bit(&mut seen_old, old_cid as usize);
            let old_pid = old_pid_of(prev_cluster_entity_ids, fallback_base, old_cid);
            overlaps.push((old_cid, old_pid, overlap));
            claims.push(OverlapClaim { new_cid: nc, old_cid, old_pid, overlap });
            old_to_new.entry(old_cid).or_default().push((nc, overlap));
        }

        new_infos.push(NewClusterInfo { member_count, new_only_count, overlaps });
    }

    let new_cluster_count = new_infos.len();

    // Deterministic 1-to-1 primary ID claim: `(overlap DESC, old_pid ASC, old_cid ASC, new_cid ASC)`.
    claims.sort_unstable_by(|a, b| {
        b.overlap
            .cmp(&a.overlap)
            .then_with(|| a.old_pid.cmp(&b.old_pid))
            .then_with(|| a.old_cid.cmp(&b.old_cid))
            .then_with(|| a.new_cid.cmp(&b.new_cid))
    });

    let mut assigned_new: Vec<Option<u64>> = vec![None; new_cluster_count];
    let mut claimed_pids: FastSet<u64> = FastSet::default();
    for c in claims {
        let nc_idx = c.new_cid as usize;
        if assigned_new[nc_idx].is_none()
            && !bit_is_set(&claimed_old, c.old_cid as usize)
            && !claimed_pids.contains(&c.old_pid)
        {
            set_bit(&mut claimed_old, c.old_cid as usize);
            claimed_pids.insert(c.old_pid);
            assigned_new[nc_idx] = Some(c.old_pid);
        }
    }

    let mut cluster_entity_ids = Vec::with_capacity(new_cluster_count);
    for assigned in assigned_new {
        if let Some(pid) = assigned {
            cluster_entity_ids.push(pid);
        } else {
            let pid = next_entity_id;
            next_entity_id = next_entity_id.saturating_add(1);
            cluster_entity_ids.push(pid);
        }
    }

    // Track which new clusters are Merge events so Split added_members avoids double-counting.
    let mut is_merge_cluster = vec![false; new_cluster_count];
    let mut events: Vec<DeltaEvent> = Vec::new();
    let mut summary =
        DeltaSummary { total_clusters: new_cluster_count as u64, next_entity_id, ..DeltaSummary::default() };

    for (nc_idx, info) in new_infos.iter().enumerate() {
        let nc = nc_idx as u32;
        let eid = cluster_entity_ids[nc_idx];

        if info.overlaps.is_empty() {
            summary.new_entities += 1;
            events.push(DeltaEvent {
                kind: DeltaEventKind::New,
                entity_id: eid,
                cluster_id: Some(nc),
                previous_entity_ids: Vec::new(),
                resulting_entity_ids: vec![eid],
                member_count: info.member_count,
                added_members: info.member_count,
                removed_members: 0,
            });
            continue;
        }

        // Base MERGE detection on `info.overlaps.len() >= 2` (distinct `old_cid`s), so even if
        // corrupted/duplicate previous PIDs were passed, merging two distinct previous clusters is
        // still classified as a `Merge`.
        if info.overlaps.len() >= 2 {
            is_merge_cluster[nc_idx] = true;
            summary.merged_entities += 1;
            let mut prev_pids: Vec<u64> = info.overlaps.iter().map(|&(_, pid, _)| pid).collect();
            prev_pids.sort_unstable();
            prev_pids.dedup();
            let mut removed_members = 0u32;
            for &(old_cid, _, overlap) in &info.overlaps {
                // Only count removed members for old clusters fully absorbed into this merge;
                // split old clusters account for their own removals on their `Split` event.
                if old_to_new.get(&old_cid).is_some_and(|dests| dests.len() == 1) {
                    let old_size = old_prev_sizes.get(&old_cid).copied().unwrap_or(overlap);
                    removed_members = removed_members.saturating_add(old_size.saturating_sub(overlap));
                }
            }
            events.push(DeltaEvent {
                kind: DeltaEventKind::Merge,
                entity_id: eid,
                cluster_id: Some(nc),
                previous_entity_ids: prev_pids,
                resulting_entity_ids: vec![eid],
                member_count: info.member_count,
                added_members: info.new_only_count,
                removed_members,
            });
            continue;
        }

        // Single previous cluster overlaps `nc`.
        let (prev_cluster, prev_entity, overlap) = info.overlaps[0];
        let is_split_source = old_to_new.get(&prev_cluster).is_some_and(|dests| dests.len() >= 2);
        if !is_split_source && eid == prev_entity {
            summary.unchanged_entities += 1;
            if emit_unchanged_events {
                let old_size = old_prev_sizes.get(&prev_cluster).copied().unwrap_or(overlap);
                let removed_members = old_size.saturating_sub(overlap);
                events.push(DeltaEvent {
                    kind: DeltaEventKind::Unchanged,
                    entity_id: prev_entity,
                    cluster_id: Some(nc),
                    previous_entity_ids: vec![prev_entity],
                    resulting_entity_ids: vec![prev_entity],
                    member_count: info.member_count,
                    added_members: info.new_only_count,
                    removed_members,
                });
            }
        }
    }

    // Emit `Split` events in deterministic `(old_pid ASC, old_cid ASC)` order.
    let mut split_sources: Vec<(u64, u32)> = old_to_new
        .iter()
        .filter(|(_, dests)| dests.len() >= 2)
        .map(|(&old_cid, _)| (old_pid_of(prev_cluster_entity_ids, fallback_base, old_cid), old_cid))
        .collect();
    split_sources.sort_unstable();

    for (old_pid, old_cid) in split_sources {
        let Some(dests) = old_to_new.get(&old_cid) else {
            continue;
        };
        summary.split_entities += 1;
        let mut resulting_entity_ids: Vec<u64> = dests.iter().map(|&(nc, _)| cluster_entity_ids[nc as usize]).collect();
        resulting_entity_ids.sort_unstable();
        resulting_entity_ids.dedup();

        let surviving: u32 = dests.iter().fold(0u32, |acc, &(_, ov)| acc.saturating_add(ov));
        let added_members: u32 = dests
            .iter()
            .filter(|&&(nc, _)| !is_merge_cluster[nc as usize])
            .fold(0u32, |acc, &(nc, _)| acc.saturating_add(new_infos[nc as usize].new_only_count));
        let old_size = old_prev_sizes.get(&old_cid).copied().unwrap_or(surviving);
        let removed_members = old_size.saturating_sub(surviving);

        events.push(DeltaEvent {
            kind: DeltaEventKind::Split,
            entity_id: old_pid,
            cluster_id: None,
            previous_entity_ids: vec![old_pid],
            resulting_entity_ids,
            member_count: surviving.saturating_add(added_members),
            added_members,
            removed_members,
        });
    }

    let surviving_old: u64 = seen_old.iter().map(|w| u64::from(w.count_ones())).sum();
    summary.retired_entities = (prev_cluster_count as u64).saturating_sub(surviving_old);

    DeltaReconciliation { cluster_entity_ids, next_entity_id, events, summary }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocking::BlockingStats;
    use crate::cluster::{ClusterConfig, cluster_records};
    use crate::model::ModelSpec;
    use crate::scoring::ScoredPair;

    fn make_table(rows: &[(&str, &str)]) -> RecordTable {
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        for &(key, name) in rows {
            let s = t.intern_source("crm");
            t.push_row(key, s, &[name, "", "", "", ""]);
        }
        t
    }

    fn make_sourced_table(rows: &[(&str, &str, &str)]) -> RecordTable {
        let mut t =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        for &(src, key, name) in rows {
            let s = t.intern_source(src);
            t.push_row(key, s, &[name, "", "", "", ""]);
        }
        t
    }

    fn pair(a: u32, b: u32) -> ScoredPair {
        ScoredPair { left: RecordId(a), right: RecordId(b), weight: 10.0, probability: 0.99, vetoed: false }
    }

    fn build_snapshot(rows: &[(&str, &str)], edges: &[(u32, u32)]) -> (RecordTable, ClusterResult, RmatchIndex) {
        let model = ModelSpec::default_person_kz();
        let table = make_table(rows);
        let scored: Vec<ScoredPair> = edges.iter().map(|&(a, b)| pair(a, b)).collect();
        let clusters = cluster_records(table.len(), &scored, &[], &ClusterConfig::default());
        let index = RmatchIndex::build("delta_test", &table, &model, &clusters, BlockingStats::default());
        (table, clusters, index)
    }

    fn build_sourced_snapshot(
        rows: &[(&str, &str, &str)],
        edges: &[(u32, u32)],
    ) -> (RecordTable, ClusterResult, RmatchIndex) {
        let model = ModelSpec::default_person_kz();
        let table = make_sourced_table(rows);
        let scored: Vec<ScoredPair> = edges.iter().map(|&(a, b)| pair(a, b)).collect();
        let clusters = cluster_records(table.len(), &scored, &[], &ClusterConfig::default());
        let index = RmatchIndex::build("delta_sourced", &table, &model, &clusters, BlockingStats::default());
        (table, clusters, index)
    }

    #[test]
    fn new_and_unchanged_with_added_removed_members_and_emit_flag() {
        // Prev: cluster 0 = {k1, k2, k3}, cluster 1 = {k4}
        let (_, _, prev_idx) = build_snapshot(&[("k1", "A"), ("k2", "A"), ("k3", "A"), ("k4", "B")], &[(0, 1), (1, 2)]);
        assert_eq!(prev_idx.cluster_count(), 2);

        // Next: cluster 0 = {k1, k2, k5} (k3 removed, k5 added -> UNCHANGED),
        //       cluster 1 = {k6, k7} (brand NEW),
        //       k4 disappeared -> 1 retired entity.
        let (new_table, new_clusters, _) = build_snapshot(
            &[("k1", "A"), ("k2", "A"), ("k5", "A"), ("k6", "C"), ("k7", "C")],
            &[(0, 1), (1, 2), (3, 4)],
        );

        let rec_all = reconcile_clusters_with_table(&prev_idx, None, None, &new_clusters, &new_table, true);
        assert_eq!(rec_all.cluster_entity_ids, vec![0, 2]);
        assert_eq!(rec_all.next_entity_id, 3);
        assert_eq!(
            rec_all.summary,
            DeltaSummary {
                total_clusters: 2,
                new_entities: 1,
                unchanged_entities: 1,
                merged_entities: 0,
                split_entities: 0,
                retired_entities: 1,
                next_entity_id: 3,
            }
        );
        assert_eq!(rec_all.events.len(), 2);
        assert_eq!(
            rec_all.events[0],
            DeltaEvent {
                kind: DeltaEventKind::Unchanged,
                entity_id: 0,
                cluster_id: Some(0),
                previous_entity_ids: vec![0],
                resulting_entity_ids: vec![0],
                member_count: 3,
                added_members: 1,
                removed_members: 1,
            }
        );
        assert_eq!(
            rec_all.events[1],
            DeltaEvent {
                kind: DeltaEventKind::New,
                entity_id: 2,
                cluster_id: Some(1),
                previous_entity_ids: Vec::new(),
                resulting_entity_ids: vec![2],
                member_count: 2,
                added_members: 2,
                removed_members: 0,
            }
        );

        // When emit_unchanged_events = false, Unchanged event is omitted but summary count is preserved.
        let rec_sparse = reconcile_clusters_with_table(&prev_idx, None, None, &new_clusters, &new_table, false);
        assert_eq!(rec_sparse.events.len(), 1);
        assert_eq!(rec_sparse.events[0].kind, DeltaEventKind::New);
        assert_eq!(rec_sparse.summary.unchanged_entities, 1);
    }

    #[test]
    fn merge_majority_wins_and_tie_breaks_by_lowest_old_pid() {
        // Case 1: Majority winner keeps ID (old_1 has 3 records, old_0 has 1 record -> merged keeps 1)
        let (_, _, prev_idx) =
            build_snapshot(&[("a1", "A"), ("b1", "B"), ("b2", "B"), ("b3", "B")], &[(1, 2), (2, 3), (1, 3)]);
        let (new_table, new_clusters, _) = build_snapshot(
            &[("a1", "A"), ("b1", "B"), ("b2", "B"), ("b3", "B")],
            &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        );
        let rec = reconcile_clusters_with_table(&prev_idx, None, None, &new_clusters, &new_table, true);
        assert_eq!(rec.cluster_entity_ids, vec![1]);
        assert_eq!(rec.summary.merged_entities, 1);
        assert_eq!(rec.events.len(), 1);
        assert_eq!(
            rec.events[0],
            DeltaEvent {
                kind: DeltaEventKind::Merge,
                entity_id: 1,
                cluster_id: Some(0),
                previous_entity_ids: vec![0, 1],
                resulting_entity_ids: vec![1],
                member_count: 4,
                added_members: 0,
                removed_members: 0,
            }
        );

        // Case 2: Exact tie (2 vs 2) broken by lowest `old_pid` (custom IDs: cid 0 -> pid 50, cid 1 -> pid 10 -> winner 10!)
        let (_, _, prev_tie) = build_snapshot(&[("a1", "A"), ("a2", "A"), ("b1", "B"), ("b2", "B")], &[(0, 1), (2, 3)]);
        let (new_tie_t, new_tie_c, _) = build_snapshot(
            &[("a1", "A"), ("a2", "A"), ("b1", "B"), ("b2", "B")],
            &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        );
        let rec_tie =
            reconcile_clusters_with_table(&prev_tie, Some(&[50, 10]), Some(100), &new_tie_c, &new_tie_t, true);
        assert_eq!(rec_tie.cluster_entity_ids, vec![10]);
        assert_eq!(rec_tie.next_entity_id, 100);
        assert_eq!(rec_tie.events[0].kind, DeltaEventKind::Merge);
        assert_eq!(rec_tie.events[0].entity_id, 10);
        assert_eq!(rec_tie.events[0].previous_entity_ids, vec![10, 50]);
    }

    #[test]
    fn split_majority_keeps_id_and_minority_gets_next_entity_id() {
        // Prev: single cluster 0 = {k1, k2, k3, k4}
        let (_, _, prev_idx) = build_snapshot(
            &[("k1", "A"), ("k2", "A"), ("k3", "A"), ("k4", "A")],
            &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        );

        // Next: cluster 0 = {k1} (minority, 1 rec), cluster 1 = {k2, k3, k4} (majority, 3 recs)
        let (new_table, new_clusters, _) =
            build_snapshot(&[("k1", "A"), ("k2", "A"), ("k3", "A"), ("k4", "A")], &[(1, 2), (1, 3), (2, 3)]);

        let rec = reconcile_clusters_with_table(&prev_idx, None, None, &new_clusters, &new_table, true);
        // Majority cluster 1 keeps ID 0; minority cluster 0 receives monotonic next_entity_id = 1.
        assert_eq!(rec.cluster_entity_ids, vec![1, 0]);
        assert_eq!(rec.next_entity_id, 2);
        assert_eq!(rec.summary.split_entities, 1);
        assert_eq!(rec.summary.unchanged_entities, 0);
        assert_eq!(rec.summary.new_entities, 0);
        assert_eq!(rec.summary.retired_entities, 0);
        assert_eq!(rec.events.len(), 1);
        assert_eq!(
            rec.events[0],
            DeltaEvent {
                kind: DeltaEventKind::Split,
                entity_id: 0,
                cluster_id: None,
                previous_entity_ids: vec![0],
                resulting_entity_ids: vec![0, 1],
                member_count: 4,
                added_members: 0,
                removed_members: 0,
            }
        );
    }

    #[test]
    fn combined_split_and_merge_emits_both_events_and_mints_id_when_both_claimed() {
        // Prev: old_0 = {a, b, c}, old_1 = {d, e, f}
        let (_, _, prev_idx) = build_snapshot(
            &[("a", "A"), ("b", "A"), ("c", "A"), ("d", "B"), ("e", "B"), ("f", "B")],
            &[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)],
        );

        // Next: nc_0 = {a, b} (keeps 0), nc_1 = {c, f} (merge of split fragments -> gets new ID 2),
        //       nc_2 = {d, e} (keeps 1).
        let (new_table, new_clusters, _) = build_snapshot(
            &[("a", "A"), ("b", "A"), ("c", "A"), ("f", "B"), ("d", "B"), ("e", "B")],
            &[(0, 1), (2, 3), (4, 5)],
        );

        let rec = reconcile_clusters_with_table(&prev_idx, None, None, &new_clusters, &new_table, true);
        assert_eq!(rec.cluster_entity_ids, vec![0, 2, 1]);
        assert_eq!(rec.next_entity_id, 3);
        assert_eq!(rec.summary.merged_entities, 1);
        assert_eq!(rec.summary.split_entities, 2);
        assert_eq!(rec.summary.retired_entities, 0);

        let merge_ev = rec.events.iter().find(|e| e.kind == DeltaEventKind::Merge).unwrap();
        assert_eq!(merge_ev.entity_id, 2);
        assert_eq!(merge_ev.cluster_id, Some(1));
        assert_eq!(merge_ev.previous_entity_ids, vec![0, 1]);
        assert_eq!(merge_ev.resulting_entity_ids, vec![2]);

        let splits: Vec<&DeltaEvent> = rec.events.iter().filter(|e| e.kind == DeltaEventKind::Split).collect();
        assert_eq!(splits.len(), 2);
        assert_eq!(splits[0].entity_id, 0);
        assert_eq!(splits[0].resulting_entity_ids, vec![0, 2]);
        assert_eq!(splits[1].entity_id, 1);
        assert_eq!(splits[1].resulting_entity_ids, vec![1, 2]);
    }

    #[test]
    fn multi_generation_refresh_v1_v2_v3_preserves_persistent_ids() {
        // Generation v1: c0={k1,k2} (id 100), c1={k3,k4} (id 200), c2={k5} (id 300)
        let (_, _, idx_v1) =
            build_snapshot(&[("k1", "A"), ("k2", "A"), ("k3", "B"), ("k4", "B"), ("k5", "C")], &[(0, 1), (2, 3)]);
        let v1_ids = [100u64, 200, 300];
        let v1_next = 301u64;

        // Generation v2: c0={k1,k2,k3,k4} (merge -> keeps 100 by lowest pid tie-break),
        //                c1={k6} (new -> gets 301), k5 retired!
        let (t_v2, c_v2, idx_v2) = build_snapshot(
            &[("k1", "A"), ("k2", "A"), ("k3", "B"), ("k4", "B"), ("k6", "D")],
            &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        );
        let r_v2 = reconcile_clusters_with_table(&idx_v1, Some(&v1_ids), Some(v1_next), &c_v2, &t_v2, true);
        assert_eq!(r_v2.cluster_entity_ids, vec![100, 301]);
        assert_eq!(r_v2.next_entity_id, 302);
        assert_eq!(r_v2.summary.merged_entities, 1);
        assert_eq!(r_v2.summary.new_entities, 1);
        assert_eq!(r_v2.summary.retired_entities, 1);

        // Generation v3: c0={k1,k2,k3} (majority of 100 -> keeps 100),
        //                c1={k4} (minority split of 100 -> gets 302),
        //                c2={k6,k7} (unchanged 301 with +1 added).
        let (t_v3, c_v3, _) = build_snapshot(
            &[("k1", "A"), ("k2", "A"), ("k3", "B"), ("k4", "B"), ("k6", "D"), ("k7", "D")],
            &[(0, 1), (1, 2), (0, 2), (4, 5)],
        );
        let r_v3 = reconcile_clusters_with_table(
            &idx_v2,
            Some(&r_v2.cluster_entity_ids),
            Some(r_v2.next_entity_id),
            &c_v3,
            &t_v3,
            true,
        );
        assert_eq!(r_v3.cluster_entity_ids, vec![100, 302, 301]);
        assert_eq!(r_v3.next_entity_id, 303);
        assert_eq!(r_v3.summary.split_entities, 1);
        assert_eq!(r_v3.summary.unchanged_entities, 1);
        assert_eq!(r_v3.summary.retired_entities, 0);
    }

    #[test]
    fn numeric_key_does_not_false_match_prev_record_id_and_jsonl_roundtrip() {
        // Prev has key "alice" at RecordId(0); new has unrelated record with numeric key "0".
        let (_, _, prev_idx) = build_snapshot(&[("alice", "Alice")], &[]);
        let (new_table, new_clusters, _) = build_snapshot(&[("0", "Bob"), ("alice", "Alice")], &[]);
        let rec = reconcile_clusters_with_table(&prev_idx, None, None, &new_clusters, &new_table, true);

        // Cluster 0 ("0") must be NEW (entity_id 1); Cluster 1 ("alice") must be UNCHANGED (entity_id 0).
        assert_eq!(rec.cluster_entity_ids, vec![1, 0]);
        assert_eq!(rec.summary.new_entities, 1);
        assert_eq!(rec.summary.unchanged_entities, 1);

        // JSONL roundtrip check
        let mut buf = Vec::new();
        write_delta_events_jsonl(&rec.events, &mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"kind\":\"NEW\""));
        assert!(lines[1].contains("\"kind\":\"UNCHANGED\""));
        let decoded: Vec<DeltaEvent> = lines.iter().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(decoded, rec.events);
    }

    #[test]
    fn multi_source_identical_record_keys_and_cross_source_delete_add_no_hijack() {
        // Prev: ("crm", "1001") in cluster 0 (pid 10), ("erp", "1001") in cluster 1 (pid 20).
        let (_, _, prev_idx) = build_sourced_snapshot(&[("crm", "1001", "Alice"), ("erp", "1001", "Bob")], &[]);
        assert_eq!(prev_idx.cluster_count(), 2);

        // Refresh 1: same two records in swapped order -> each MUST preserve its own source's entity ID!
        let (t1, c1, _) = build_sourced_snapshot(&[("erp", "1001", "Bob"), ("crm", "1001", "Alice")], &[]);
        let r1 = reconcile_clusters_with_table(&prev_idx, Some(&[10, 20]), Some(21), &c1, &t1, true);
        assert_eq!(r1.cluster_entity_ids, vec![20, 10]);
        assert_eq!(r1.summary.unchanged_entities, 2);
        assert_eq!(r1.summary.split_entities, 0);
        assert_eq!(r1.summary.retired_entities, 0);

        // Refresh 2: cross-source delete-and-add -> ("crm", "1001") deleted, ("billing", "1001") added.
        // ("billing", "1001") MUST NOT hijack ("crm", "1001")'s entity ID 10!
        let (t2, c2, _) = build_sourced_snapshot(&[("billing", "1001", "Charlie"), ("erp", "1001", "Bob")], &[]);
        let r2 = reconcile_clusters_with_table(&prev_idx, Some(&[10, 20]), Some(21), &c2, &t2, true);
        assert_eq!(r2.cluster_entity_ids, vec![21, 20]);
        assert_eq!(r2.summary.new_entities, 1);
        assert_eq!(r2.summary.unchanged_entities, 1);
        assert_eq!(r2.summary.retired_entities, 1);
        assert_eq!(r2.next_entity_id, 22);
    }

    #[test]
    fn truncated_and_duplicate_prev_entity_ids_keep_all_assigned_ids_unique_and_emit_merge() {
        // Case A: Truncated prev_cluster_entity_ids where explicit ID 2 would collide with naive fallback `old_cid = 2`!
        // Prev has 3 clusters: cid 0 = {k0}, cid 1 = {k1}, cid 2 = {k2}.
        // Explicit ids = [2] (truncated: only cid 0 is provided; cid 1 -> 3, cid 2 -> 4, next starts at 5!).
        let (_, _, prev_trunc) = build_snapshot(&[("k0", "A"), ("k1", "B"), ("k2", "C")], &[]);
        let (t_trunc, c_trunc, _) = build_snapshot(&[("k0", "A"), ("k1", "B"), ("k2", "C"), ("k3", "D")], &[]);
        let r_trunc = reconcile_clusters_with_table(&prev_trunc, Some(&[2]), None, &c_trunc, &t_trunc, true);
        assert_eq!(r_trunc.cluster_entity_ids, vec![2, 3, 4, 5]);
        assert_eq!(r_trunc.next_entity_id, 6);
        let uniq: FastSet<u64> = r_trunc.cluster_entity_ids.iter().copied().collect();
        assert_eq!(uniq.len(), r_trunc.cluster_entity_ids.len());

        // Case B: Duplicate previous PIDs `[7, 7]` across two distinct previous clusters.
        // Subcase B1: Both survive separately -> second cluster MUST receive a fresh unique ID (no duplicate 7)!
        let (_, _, prev_dup) = build_snapshot(&[("a1", "A"), ("b1", "B")], &[]);
        let (t_sep, c_sep, _) = build_snapshot(&[("a1", "A"), ("b1", "B")], &[]);
        let r_sep = reconcile_clusters_with_table(&prev_dup, Some(&[7, 7]), Some(8), &c_sep, &t_sep, true);
        assert_eq!(r_sep.cluster_entity_ids, vec![7, 8]);
        assert_eq!(r_sep.next_entity_id, 9);

        // Subcase B2: Both distinct previous clusters merge into one -> MUST still emit a MERGE event!
        let (t_mrg, c_mrg, _) = build_snapshot(&[("a1", "A"), ("b1", "B")], &[(0, 1)]);
        let r_mrg = reconcile_clusters_with_table(&prev_dup, Some(&[7, 7]), Some(8), &c_mrg, &t_mrg, true);
        assert_eq!(r_mrg.cluster_entity_ids, vec![7]);
        assert_eq!(r_mrg.summary.merged_entities, 1);
        assert_eq!(r_mrg.events.len(), 1);
        assert_eq!(r_mrg.events[0].kind, DeltaEventKind::Merge);
    }

    #[test]
    fn duplicate_keys_in_new_cluster_do_not_double_count_overlap_or_undercount_removed() {
        // Prev: single cluster 0 = {k1, k2} (size 2).
        let (_, _, prev_idx) = build_snapshot(&[("k1", "A"), ("k2", "A")], &[(0, 1)]);

        // Next: single cluster 0 = {k1, k1} (duplicate k1; k2 was removed!).
        let (new_table, new_clusters, _) = build_snapshot(&[("k1", "A"), ("k1", "A")], &[(0, 1)]);
        let rec = reconcile_clusters_with_table(&prev_idx, None, None, &new_clusters, &new_table, true);

        assert_eq!(rec.cluster_entity_ids, vec![0]);
        assert_eq!(rec.summary.unchanged_entities, 1);
        assert_eq!(rec.events.len(), 1);
        assert_eq!(
            rec.events[0],
            DeltaEvent {
                kind: DeltaEventKind::Unchanged,
                entity_id: 0,
                cluster_id: Some(0),
                previous_entity_ids: vec![0],
                resulting_entity_ids: vec![0],
                member_count: 2,
                added_members: 1,
                removed_members: 1,
            }
        );
    }
}
