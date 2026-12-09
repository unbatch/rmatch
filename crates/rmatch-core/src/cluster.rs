//! Parallel lock-free Afforest WCC clustering, local Anti-Chaining Correlation Clustering
//! respecting `cannot-link` vetoes, and Golden Record survivorship.

use std::collections::{BTreeMap, HashMap};
#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicU32, Ordering};

use serde::{Deserialize, Serialize};

use crate::hash::{FastMap, FastSet};
use crate::model::SurvivorshipStrategy;
use crate::scoring::ScoredPair;
use crate::storage::{ClusterId, RecordId, RecordTable, SourceId};

/// Configuration for entity clustering and anti-chaining refinement.
#[derive(Debug, Clone, Copy)]
pub struct ClusterConfig {
    pub match_threshold: f64,
    pub anti_chaining: bool,
    /// Correlation clustering cut threshold (edges above attract, missing edges repel).
    pub cut_threshold: f64,
    /// Repulsion penalty assigned to absent edges inside a local WCC component (`> 0`).
    pub missing_edge_penalty: f64,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self { match_threshold: 0.85, anti_chaining: true, cut_threshold: 0.65, missing_edge_penalty: 0.10 }
    }
}

/// Summary statistics for a clustering run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClusterSummary {
    pub record_count: usize,
    pub cluster_count: usize,
    pub singleton_clusters: usize,
    pub multi_record_clusters: usize,
    pub max_cluster_size: usize,
    pub anti_chaining_splits: usize,
    pub cannot_link_conflicts_resolved: usize,
}

/// Complete clustering result mapping every [`RecordId`] to a compact [`ClusterId`].
#[derive(Debug, Clone)]
pub struct ClusterResult {
    /// `record_to_cluster[rec_id]` -> compact `ClusterId(0..cluster_count)`.
    pub record_to_cluster: Vec<ClusterId>,
    /// CSR offsets into `cluster_members` (`len == cluster_count + 1`).
    pub cluster_off: Vec<u32>,
    /// Member `RecordId`s grouped by `ClusterId`, sorted ascending within each cluster.
    pub cluster_members: Vec<RecordId>,
    /// Mean internal match probability per cluster (`1.0` for singletons).
    pub cluster_confidence: Vec<f32>,
    pub summary: ClusterSummary,
}

impl ClusterResult {
    #[must_use]
    #[inline]
    pub fn cluster_count(&self) -> usize {
        self.cluster_confidence.len()
    }

    #[must_use]
    #[inline]
    pub fn members_of(&self, cid: ClusterId) -> &[RecordId] {
        let s = self.cluster_off[cid.as_usize()] as usize;
        let e = self.cluster_off[cid.as_usize() + 1] as usize;
        &self.cluster_members[s..e]
    }
}

/// Canonical Golden Record synthesized from a resolved entity cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldenRecord {
    pub cluster_id: u32,
    pub member_count: usize,
    pub member_ids: Vec<String>,
    pub confidence: f32,
    pub fields: BTreeMap<String, String>,
    /// Provenance lineage mapping `column_name -> source record key` that supplied the surviving value.
    pub lineage: BTreeMap<String, String>,
}

/// Compute weakly connected components via Afforest / lock-free union-find (`4 * N` bytes).
///
/// Returns `root[u]` = minimum `RecordId` in `u`'s component.
#[must_use]
pub fn afforest_wcc(n: usize, edges: &[(RecordId, RecordId)]) -> Vec<u32> {
    if n == 0 {
        return Vec::new();
    }
    #[cfg(not(target_family = "wasm"))]
    if n >= 65_536 && edges.len() >= 65_536 {
        return afforest_wcc_parallel(n, edges);
    }
    afforest_wcc_serial(n, edges)
}

fn afforest_wcc_serial(n: usize, edges: &[(RecordId, RecordId)]) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for &(a, b) in edges {
        let mut u = a.0 as usize;
        let mut v = b.0 as usize;
        if u >= n || v >= n || u == v {
            continue;
        }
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
    // Full path compression so every node points directly to its minimum root
    for i in 0..n {
        let mut r = parent[i] as usize;
        while parent[r] as usize != r {
            r = parent[r] as usize;
        }
        parent[i] = r as u32;
    }
    parent
}

#[cfg(not(target_family = "wasm"))]
fn afforest_wcc_parallel(n: usize, edges: &[(RecordId, RecordId)]) -> Vec<u32> {
    let parent: Vec<AtomicU32> = (0..n as u32).map(AtomicU32::new).collect();
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(16);
    let chunk = edges.len().div_ceil(threads).max(1);

    std::thread::scope(|s| {
        for slice in edges.chunks(chunk) {
            let p_ref = &parent;
            s.spawn(move || {
                for &(a, b) in slice {
                    let mut u = a.0;
                    let mut v = b.0;
                    if (u as usize) >= n || (v as usize) >= n || u == v {
                        continue;
                    }
                    loop {
                        u = find_atomic(p_ref, u);
                        v = find_atomic(p_ref, v);
                        if u == v {
                            break;
                        }
                        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                        if p_ref[hi as usize]
                            .compare_exchange_weak(hi, lo, Ordering::Relaxed, Ordering::Relaxed)
                            .is_ok()
                        {
                            break;
                        }
                    }
                }
            });
        }
    });

    // Compress in-place (reuses `Vec<AtomicU32>` -> `Vec<u32>` with zero extra allocation)
    let mut flat: Vec<u32> = parent.into_iter().map(AtomicU32::into_inner).collect();
    for i in 0..n {
        let mut r = flat[i] as usize;
        while flat[r] as usize != r {
            r = flat[r] as usize;
        }
        flat[i] = r as u32;
    }
    flat
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn find_atomic(parent: &[AtomicU32], mut u: u32) -> u32 {
    loop {
        let p = parent[u as usize].load(Ordering::Relaxed);
        if p == u {
            return u;
        }
        let gp = parent[p as usize].load(Ordering::Relaxed);
        if gp != p {
            let _ = parent[u as usize].compare_exchange_weak(p, gp, Ordering::Relaxed, Ordering::Relaxed);
        }
        u = gp;
    }
}

/// Cluster `n` records from scored match pairs and `cannot-link` vetoes using Afforest WCC
/// followed by local Anti-Chaining Correlation Clustering respecting all `cannot-link` constraints.
#[must_use]
pub fn cluster_records(
    n: usize,
    scored_pairs: &[ScoredPair],
    extra_cannot_links: &[(RecordId, RecordId)],
    cfg: &ClusterConfig,
) -> ClusterResult {
    cluster_records_with_sources(n, scored_pairs, extra_cannot_links, None, cfg)
}

/// Same as [`cluster_records`], optionally accepting per-record `source_ids` for `LinkOnly` bipartite clustering.
///
/// When `link_only_source_ids` is `Some(sids)`, absent intra-source pairs (`sids[u] == sids[v]`) are treated
/// as neutral (`0.0` weight) rather than repelling (`-missing_edge_penalty`) because `LinkOnly` blocking
/// never evaluates intra-source pairs.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn cluster_records_with_sources(
    n: usize,
    scored_pairs: &[ScoredPair],
    extra_cannot_links: &[(RecordId, RecordId)],
    link_only_source_ids: Option<&[SourceId]>,
    cfg: &ClusterConfig,
) -> ClusterResult {
    if n == 0 {
        return ClusterResult {
            record_to_cluster: Vec::new(),
            cluster_off: vec![0],
            cluster_members: Vec::new(),
            cluster_confidence: Vec::new(),
            summary: ClusterSummary::default(),
        };
    }

    let mut match_edges: Vec<(RecordId, RecordId)> = Vec::new();
    let mut cannot_links: FastSet<(u32, u32)> = FastSet::default();

    for p in scored_pairs {
        let (a, b) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
        if a == b || (b as usize) >= n {
            continue;
        }
        if p.vetoed {
            cannot_links.insert((a, b));
        } else if f64::from(p.probability) >= cfg.match_threshold {
            match_edges.push((RecordId(a), RecordId(b)));
        }
    }
    for &(la, lb) in extra_cannot_links {
        let (a, b) = if la < lb { (la.0, lb.0) } else { (lb.0, la.0) };
        if a != b && (b as usize) < n {
            cannot_links.insert((a, b));
        }
    }

    // Step 1: Afforest WCC on accepted match edges (`4 * N` bytes, zero singleton HashMap overhead)
    let roots = afforest_wcc(n, &match_edges);
    drop(match_edges);

    let mut root_sizes = vec![0u32; n];
    for &r in &roots {
        root_sizes[r as usize] += 1;
    }

    // Group ONLY multi-record components (size >= 2); singletons allocate zero Vecs.
    let mut root_to_multi_idx = vec![u32::MAX; n];
    let mut multi_comps: Vec<Vec<u32>> = Vec::new();
    for (rec, &root) in roots.iter().enumerate() {
        let sz = root_sizes[root as usize];
        if sz < 2 {
            continue;
        }
        let slot = &mut root_to_multi_idx[root as usize];
        if *slot == u32::MAX {
            *slot = multi_comps.len() as u32;
            multi_comps.push(Vec::with_capacity(sz as usize));
        }
        multi_comps[*slot as usize].push(rec as u32);
    }
    drop(root_to_multi_idx);

    // Index weights ONLY for intra-component pairs inside multi-record components.
    let mut edge_weights: FastMap<(u32, u32), f32> = FastMap::default();
    if !multi_comps.is_empty() {
        for p in scored_pairs {
            if p.vetoed {
                continue;
            }
            let (a, b) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
            if a == b || (b as usize) >= n {
                continue;
            }
            let ra = roots[a as usize];
            if ra == roots[b as usize] && root_sizes[ra as usize] >= 2 {
                edge_weights.entry((a, b)).and_modify(|w| *w = w.max(p.probability)).or_insert(p.probability);
            }
        }
    }

    // Step 2: Local Anti-Chaining Correlation Clustering on multi-record components (parallelized on native targets)
    let (mut refined_clusters, anti_chaining_splits, cannot_link_conflicts_resolved) =
        refine_multi_components(multi_comps, &edge_weights, &cannot_links, link_only_source_ids, cfg);

    for c in &mut refined_clusters {
        c.sort_unstable();
    }
    refined_clusters.sort_unstable_by_key(|c| c[0]);
    let refined_confidences =
        compute_refined_cluster_confidences(&refined_clusters, &edge_weights, cfg.match_threshold);

    // Step 3: Two-way merge of untouched singletons (0..n where root_sizes[roots[r]] == 1)
    // and sorted refined_clusters directly into flat CSR arrays — zero singleton Vec allocations!
    let singleton_base_count = roots.iter().filter(|&&r| root_sizes[r as usize] == 1).count();
    let c_count = singleton_base_count + refined_clusters.len();
    let mut record_to_cluster = vec![ClusterId(0); n];
    let mut cluster_off = Vec::with_capacity(c_count + 1);
    let mut cluster_members = Vec::with_capacity(n);
    let mut cluster_confidence = Vec::with_capacity(c_count);
    let mut singletons = 0usize;
    let mut max_cluster_size = 0usize;

    cluster_off.push(0);
    let mut s_rec = 0usize;
    let mut m_idx = 0usize;
    let mut cid = 0u32;

    loop {
        while s_rec < n && root_sizes[roots[s_rec] as usize] != 1 {
            s_rec += 1;
        }
        let next_s = if s_rec < n { Some(s_rec as u32) } else { None };
        let next_m = refined_clusters.get(m_idx).map(|c| c[0]);
        match (next_s, next_m) {
            (None, None) => break,
            (Some(sr), None) => {
                max_cluster_size = max_cluster_size.max(1);
                singletons += 1;
                cluster_confidence.push(1.0);
                record_to_cluster[sr as usize] = ClusterId(cid);
                cluster_members.push(RecordId(sr));
                cluster_off.push(cluster_members.len() as u32);
                cid += 1;
                s_rec += 1;
            }
            (Some(sr), Some(mr)) if sr < mr => {
                max_cluster_size = max_cluster_size.max(1);
                singletons += 1;
                cluster_confidence.push(1.0);
                record_to_cluster[sr as usize] = ClusterId(cid);
                cluster_members.push(RecordId(sr));
                cluster_off.push(cluster_members.len() as u32);
                cid += 1;
                s_rec += 1;
            }
            (_, Some(_)) => {
                let members = &refined_clusters[m_idx];
                max_cluster_size = max_cluster_size.max(members.len());
                if members.len() == 1 {
                    singletons += 1;
                }
                cluster_confidence.push(refined_confidences[m_idx]);
                for &r in members {
                    record_to_cluster[r as usize] = ClusterId(cid);
                    cluster_members.push(RecordId(r));
                }
                cluster_off.push(cluster_members.len() as u32);
                cid += 1;
                m_idx += 1;
            }
        }
    }

    let summary = ClusterSummary {
        record_count: n,
        cluster_count: c_count,
        singleton_clusters: singletons,
        multi_record_clusters: c_count - singletons,
        max_cluster_size,
        anti_chaining_splits,
        cannot_link_conflicts_resolved,
    };

    ClusterResult { record_to_cluster, cluster_off, cluster_members, cluster_confidence, summary }
}

/// Compute per-cluster confidence for `refined_clusters` in `O(|V_multi| + |E|)` (never `O(k^2)`).
pub(crate) fn compute_refined_cluster_confidences(
    refined_clusters: &[Vec<u32>],
    edge_weights: &FastMap<(u32, u32), f32>,
    fallback_threshold: f64,
) -> Vec<f32> {
    let m = refined_clusters.len();
    let mut confs = vec![1.0f32; m];
    let mut multi_nodes = 0usize;
    for c in refined_clusters {
        if c.len() > 1 {
            multi_nodes += c.len();
        }
    }
    if multi_nodes == 0 {
        return confs;
    }

    let mut rec_to_cidx: FastMap<u32, u32> =
        FastMap::with_capacity_and_hasher(multi_nodes, std::hash::BuildHasherDefault::default());
    for (cidx, members) in refined_clusters.iter().enumerate() {
        if members.len() > 1 {
            for &r in members {
                rec_to_cidx.insert(r, cidx as u32);
            }
        }
    }

    let mut sums = vec![0.0f64; m];
    let mut cnts = vec![0u32; m];
    for (&(u, v), &w) in edge_weights {
        if let (Some(&cu), Some(&cv)) = (rec_to_cidx.get(&u), rec_to_cidx.get(&v))
            && cu == cv
        {
            sums[cu as usize] += f64::from(w);
            cnts[cu as usize] += 1;
        }
    }

    let fallback = (fallback_threshold as f32).clamp(0.0, 1.0);
    for (cidx, members) in refined_clusters.iter().enumerate() {
        if members.len() > 1 {
            let c = cnts[cidx];
            confs[cidx] = if c > 0 { ((sums[cidx] / f64::from(c)) as f32).clamp(0.0, 1.0) } else { fallback };
        }
    }
    confs
}

/// CSR adjacency index built once in `O(|E|)` for large components (`k > 256`) so sparse refinement stays linear.
struct SparseEdgeAdj {
    by_node: FastMap<u32, Vec<(u32, f32)>>,
}

impl SparseEdgeAdj {
    fn build_for_large(multi_comps: &[Vec<u32>], edge_weights: &FastMap<(u32, u32), f32>) -> Option<Self> {
        let mut large_nodes: FastSet<u32> = FastSet::default();
        for comp in multi_comps {
            if comp.len() > 256 {
                large_nodes.extend(comp.iter().copied());
            }
        }
        if large_nodes.is_empty() {
            return None;
        }
        let mut by_node: FastMap<u32, Vec<(u32, f32)>> =
            FastMap::with_capacity_and_hasher(large_nodes.len(), std::hash::BuildHasherDefault::default());
        for (&(u, v), &w) in edge_weights {
            if large_nodes.contains(&u) && large_nodes.contains(&v) {
                by_node.entry(u).or_default().push((v, w));
                by_node.entry(v).or_default().push((u, w));
            }
        }
        Some(Self { by_node })
    }
}

/// Adjacency index over `cannot_links` built once in `O(|CL|)` to avoid `O(k^2)` per-component scans.
struct CannotLinkAdj {
    by_node: FastMap<u32, Vec<u32>>,
}

impl CannotLinkAdj {
    fn build(cannot_links: &FastSet<(u32, u32)>) -> Option<Self> {
        if cannot_links.is_empty() {
            return None;
        }
        let mut by_node: FastMap<u32, Vec<u32>> = FastMap::with_capacity_and_hasher(
            cannot_links.len().saturating_mul(2),
            std::hash::BuildHasherDefault::default(),
        );
        for &(a, b) in cannot_links {
            by_node.entry(a).or_default().push(b);
            by_node.entry(b).or_default().push(a);
        }
        Some(Self { by_node })
    }

    fn collect_local(&self, comp: &[u32]) -> Vec<(usize, usize)> {
        let has_any = comp.iter().any(|u| self.by_node.contains_key(u));
        if !has_any {
            return Vec::new();
        }
        let mut local_idx: FastMap<u32, usize> =
            FastMap::with_capacity_and_hasher(comp.len(), std::hash::BuildHasherDefault::default());
        for (i, &u) in comp.iter().enumerate() {
            local_idx.insert(u, i);
        }
        let mut out = Vec::new();
        for (i, &u) in comp.iter().enumerate() {
            if let Some(nbrs) = self.by_node.get(&u) {
                for &v in nbrs {
                    if let Some(&j) = local_idx.get(&v)
                        && i < j
                    {
                        out.push((i, j));
                    }
                }
            }
        }
        out
    }
}

fn refine_one_component(
    comp: Vec<u32>,
    edge_weights: &FastMap<(u32, u32), f32>,
    sparse_adj: Option<&SparseEdgeAdj>,
    cl_adj: Option<&CannotLinkAdj>,
    link_only_source_ids: Option<&[SourceId]>,
    cfg: &ClusterConfig,
    out_clusters: &mut Vec<Vec<u32>>,
    splits: &mut usize,
    cl_resolved: &mut usize,
) {
    let local_cl = cl_adj.map_or_else(Vec::new, |adj| adj.collect_local(&comp));
    if comp.len() == 2 {
        if local_cl.is_empty() {
            out_clusters.push(comp);
        } else {
            *cl_resolved += 1;
            *splits += 1;
            out_clusters.push(vec![comp[0]]);
            out_clusters.push(vec![comp[1]]);
        }
        return;
    }
    if !cfg.anti_chaining && local_cl.is_empty() {
        out_clusters.push(comp);
        return;
    }
    let subclusters =
        refine_component_correlation(&comp, edge_weights, sparse_adj, &local_cl, link_only_source_ids, cfg);
    if subclusters.len() > 1 {
        *splits += 1;
        *cl_resolved += local_cl.len();
    }
    out_clusters.extend(subclusters);
}

pub(crate) fn refine_multi_components(
    multi_comps: Vec<Vec<u32>>,
    edge_weights: &FastMap<(u32, u32), f32>,
    cannot_links: &FastSet<(u32, u32)>,
    link_only_source_ids: Option<&[SourceId]>,
    cfg: &ClusterConfig,
) -> (Vec<Vec<u32>>, usize, usize) {
    let cl_adj = CannotLinkAdj::build(cannot_links);
    let sparse_adj = SparseEdgeAdj::build_for_large(&multi_comps, edge_weights);

    #[cfg(not(target_family = "wasm"))]
    if multi_comps.len() >= 1_024 {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(16);
        if threads > 1 {
            let chunk = multi_comps.len().div_ceil(threads).max(1);
            let mut owned_chunks: Vec<Vec<Vec<u32>>> = Vec::with_capacity(threads);
            let mut it = multi_comps.into_iter();
            loop {
                let c: Vec<Vec<u32>> = it.by_ref().take(chunk).collect();
                if c.is_empty() {
                    break;
                }
                owned_chunks.push(c);
            }
            let sparse_ref = sparse_adj.as_ref();
            let cl_adj_ref = cl_adj.as_ref();
            let partials: Vec<(Vec<Vec<u32>>, usize, usize)> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(owned_chunks.len());
                for batch in owned_chunks {
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(batch.len());
                        let mut splits = 0usize;
                        let mut conflicts = 0usize;
                        for comp in batch {
                            refine_one_component(
                                comp,
                                edge_weights,
                                sparse_ref,
                                cl_adj_ref,
                                link_only_source_ids,
                                cfg,
                                &mut out,
                                &mut splits,
                                &mut conflicts,
                            );
                        }
                        (out, splits, conflicts)
                    }));
                }
                handles.into_iter().map(|h| h.join().expect("cluster refine worker panicked")).collect()
            });
            let total_cap: usize = partials.iter().map(|p| p.0.len()).sum();
            let mut all_out = Vec::with_capacity(total_cap);
            let mut total_splits = 0usize;
            let mut total_cl = 0usize;
            for (out, sp, cl) in partials {
                all_out.extend(out);
                total_splits += sp;
                total_cl += cl;
            }
            return (all_out, total_splits, total_cl);
        }
    }

    let mut out = Vec::with_capacity(multi_comps.len());
    let mut splits = 0usize;
    let mut cl_resolved = 0usize;
    for comp in multi_comps {
        refine_one_component(
            comp,
            edge_weights,
            sparse_adj.as_ref(),
            cl_adj.as_ref(),
            link_only_source_ids,
            cfg,
            &mut out,
            &mut splits,
            &mut cl_resolved,
        );
    }
    (out, splits, cl_resolved)
}

/// Local Weighted Correlation Clustering inside one WCC component respecting hard `cannot-link` constraints.
///
/// Maximizes `sum_{u < v, same cluster} signed_weight(u, v)` where:
/// - `cannot_link(u, v)` => hard forbidden (never placed in the same cluster),
/// - present edge `(u, v)` => `prob(u, v) - cut_threshold`,
/// - absent intra-source pair in `LinkOnly` mode => `0.0` (neutral, never evaluated),
/// - absent edge `(u, v)` => `-missing_edge_penalty`.
fn refine_component_correlation(
    comp: &[u32],
    edge_weights: &FastMap<(u32, u32), f32>,
    sparse_adj: Option<&SparseEdgeAdj>,
    local_cl: &[(usize, usize)],
    link_only_source_ids: Option<&[SourceId]>,
    cfg: &ClusterConfig,
) -> Vec<Vec<u32>> {
    let k = comp.len();

    // Fast path for huge components (> 256 nodes): O(|V| + |E|) greedy correlation clustering using sparse CSR adjacency
    if k > 256 {
        return refine_large_component_sparse(comp, sparse_adj, local_cl, link_only_source_ids, cfg);
    }

    // Build dense k x k signed weight matrix and hard cannot-link bitmap
    let mut weights = vec![-cfg.missing_edge_penalty; k * k];
    let mut forbidden = vec![false; k * k];
    for i in 0..k {
        weights[i * k + i] = 0.0;
        let si = link_only_source_ids.and_then(|s| s.get(comp[i] as usize).copied());
        for j in (i + 1)..k {
            let key = (comp[i], comp[j]);
            if let Some(&prob) = edge_weights.get(&key) {
                let sw = f64::from(prob) - cfg.cut_threshold;
                weights[i * k + j] = sw;
                weights[j * k + i] = sw;
            } else if let Some(s_i) = si
                && link_only_source_ids.and_then(|s| s.get(comp[j] as usize).copied()) == Some(s_i)
            {
                weights[i * k + j] = 0.0;
                weights[j * k + i] = 0.0;
            }
        }
    }
    for &(i, j) in local_cl {
        forbidden[i * k + j] = true;
        forbidden[j * k + i] = true;
        weights[i * k + j] = f64::NEG_INFINITY;
        weights[j * k + i] = f64::NEG_INFINITY;
    }

    // Order nodes by descending positive incident weight (anchors cliques first!)
    let mut order: Vec<usize> = (0..k).collect();
    let pos_deg: Vec<f64> = (0..k)
        .map(|i| {
            (0..k)
                .filter(|&j| j != i && !forbidden[i * k + j] && weights[i * k + j] > 0.0)
                .map(|j| weights[i * k + j])
                .sum()
        })
        .collect();
    order.sort_by(|&a, &b| pos_deg[b].total_cmp(&pos_deg[a]).then_with(|| a.cmp(&b)));

    // Phase 1: Greedy correlation initialization (each node joins the best compatible cluster with positive gain, else starts new cluster)
    let mut assign = vec![usize::MAX; k];
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for &u in &order {
        let mut best_c: Option<usize> = None;
        let mut best_gain = 0.0_f64;
        for (cid, members) in clusters.iter().enumerate() {
            if members.iter().any(|&v| forbidden[u * k + v]) {
                continue;
            }
            let gain: f64 = members.iter().map(|&v| weights[u * k + v]).sum();
            if gain > best_gain {
                best_gain = gain;
                best_c = Some(cid);
            }
        }
        if let Some(cid) = best_c {
            assign[u] = cid;
            clusters[cid].push(u);
        } else {
            let cid = clusters.len();
            assign[u] = cid;
            clusters.push(vec![u]);
        }
    }

    // Phases 2–4: Alternate local moves, positive-cut merges, and negative-cut bisection / disconnected
    // component splits until convergence. Every accepted move strictly improves the correlation objective
    // (or splits a 0-cut disconnected positive subgraph), so termination is guaranteed.
    for _round in 0..8 {
        let mut round_changed = false;

        // Phase 2: Iterative local-move refinement (strictly improves correlation objective while preserving cannot-link)
        for _ in 0..16 {
            let mut moved = false;
            for &u in &order {
                let cur_c = assign[u];
                let cur_gain: f64 = clusters[cur_c].iter().filter(|&&v| v != u).map(|&v| weights[u * k + v]).sum();

                let mut best_target: Option<usize> = None; // Some(cid) or Some(usize::MAX) = singleton
                let mut best_delta = 1e-9_f64;

                // Option A: move u to its own singleton cluster (gain = 0)
                if clusters[cur_c].len() > 1 && (0.0 - cur_gain) > best_delta {
                    best_delta = -cur_gain;
                    best_target = Some(usize::MAX);
                }

                // Option B: move u to another existing compatible cluster
                for (cid, members) in clusters.iter().enumerate() {
                    if cid == cur_c || members.is_empty() {
                        continue;
                    }
                    if members.iter().any(|&v| forbidden[u * k + v]) {
                        continue;
                    }
                    let gain: f64 = members.iter().map(|&v| weights[u * k + v]).sum();
                    let delta = gain - cur_gain;
                    if delta > best_delta {
                        best_delta = delta;
                        best_target = Some(cid);
                    }
                }

                if let Some(target) = best_target {
                    clusters[cur_c].retain(|&x| x != u);
                    if target == usize::MAX {
                        let new_cid = clusters.len();
                        assign[u] = new_cid;
                        clusters.push(vec![u]);
                    } else {
                        assign[u] = target;
                        clusters[target].push(u);
                    }
                    moved = true;
                    round_changed = true;
                }
            }
            if !moved {
                break;
            }
        }

        // Phase 3: Merge any pair of non-empty clusters with strictly positive net cut & zero cannot-link
        loop {
            let mut merged = false;
            'outer: for a in 0..clusters.len() {
                if clusters[a].is_empty() {
                    continue;
                }
                for b in (a + 1)..clusters.len() {
                    if clusters[b].is_empty() {
                        continue;
                    }
                    let mut ok = true;
                    let mut net = 0.0_f64;
                    for &u in &clusters[a] {
                        for &v in &clusters[b] {
                            if forbidden[u * k + v] {
                                ok = false;
                                break;
                            }
                            net += weights[u * k + v];
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok && net > 1e-9 {
                        let moved_nodes = std::mem::take(&mut clusters[b]);
                        for &node in &moved_nodes {
                            assign[node] = a;
                        }
                        clusters[a].extend(moved_nodes);
                        merged = true;
                        round_changed = true;
                        break 'outer;
                    }
                }
            }
            if !merged {
                break;
            }
        }

        // Phase 4: Escape single-node-move local optima (e.g., two dense cliques joined by 1+ weak bridges)
        // via positive-subgraph connectivity checks and multi-seed 2-way negative-cut bisection.
        let mut any_split = false;
        loop {
            let mut did_split = false;
            for c_idx in 0..clusters.len() {
                if clusters[c_idx].len() < 2 {
                    continue;
                }
                if let Some((part0, part1)) = find_best_cluster_split(&clusters[c_idx], k, &weights) {
                    let new_cid = clusters.len();
                    for &node in &part0 {
                        assign[node] = c_idx;
                    }
                    for &node in &part1 {
                        assign[node] = new_cid;
                    }
                    clusters[c_idx] = part0;
                    clusters.push(part1);
                    did_split = true;
                    any_split = true;
                    round_changed = true;
                    break;
                }
            }
            if !did_split {
                break;
            }
        }

        // Re-run Phases 2–3 whenever Phase 4 split a cluster so nodes previously blocked by a bridge can re-attach.
        if !any_split || !round_changed {
            break;
        }
    }

    clusters.into_iter().filter(|c| !c.is_empty()).map(|c| c.into_iter().map(|idx| comp[idx]).collect()).collect()
}

/// BFS shortest-path distances inside `members` along strictly positive edges (`weights[u, v] > 0.0`).
fn bfs_pos_distances(members: &[usize], k: usize, weights: &[f64], src: usize) -> Vec<u32> {
    let m = members.len();
    let mut dist = vec![u32::MAX; m];
    let mut queue = Vec::with_capacity(m);
    dist[src] = 0;
    queue.push(src);
    let mut head = 0usize;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        let cur_node = members[cur];
        let next_d = dist[cur] + 1;
        for j in 0..m {
            if dist[j] == u32::MAX && weights[cur_node * k + members[j]] > 0.0 {
                dist[j] = next_d;
                queue.push(j);
            }
        }
    }
    dist
}

/// Find a strictly improving 2-way split `(part0, part1)` for one cluster:
/// 1. If the positive-edge subgraph is disconnected (even for `m = 2, 3`), split off the first
///    connected component whenever `cut <= 0.0`.
/// 2. Otherwise (for `m >= 4`), run 2-way negative-cut bisection from both the BFS-diameter endpoints
///    and the most-repulsive lowest-overlap pair, breaking weight ties by BFS distance, and return
///    the split with the most negative cut (`cut < -1e-9`).
fn find_best_cluster_split(members: &[usize], k: usize, weights: &[f64]) -> Option<(Vec<usize>, Vec<usize>)> {
    let m = members.len();
    let d0 = bfs_pos_distances(members, k, weights, 0);

    // 1. Disconnected positive subgraph check
    if d0.contains(&u32::MAX) {
        let mut part0 = Vec::new();
        let mut part1 = Vec::new();
        for (i, &node) in members.iter().enumerate() {
            if d0[i] == u32::MAX {
                part1.push(node);
            } else {
                part0.push(node);
            }
        }
        let mut cut = 0.0_f64;
        for &u in &part0 {
            for &v in &part1 {
                cut += weights[u * k + v];
            }
        }
        if cut <= 0.0 {
            return Some((part0, part1));
        }
    }

    if m < 4 {
        return None;
    }

    // 2. Candidate seed pairs:
    //    (a) BFS diameter endpoints (far_a, far_b) — naturally land on opposite sides of weak bridges.
    //    (b) Most repulsive pair (min weight) breaking ties by fewest shared positive neighbors.
    let far_a = (0..m).filter(|&i| d0[i] != u32::MAX).max_by_key(|&i| (d0[i], i)).unwrap_or(0);
    let da = bfs_pos_distances(members, k, weights, far_a);
    let far_b = (0..m)
        .filter(|&i| da[i] != u32::MAX && i != far_a)
        .max_by_key(|&i| (da[i], i))
        .unwrap_or_else(|| usize::from(far_a == 0));

    let mut seeds: Vec<(usize, usize)> = Vec::with_capacity(2);
    if far_a != far_b {
        seeds.push((far_a, far_b));
    }

    let mut best_neg: Option<(usize, usize, f64, usize)> = None;
    for i in 0..m {
        for j in (i + 1)..m {
            let w = weights[members[i] * k + members[j]];
            if w >= 0.0 {
                continue;
            }
            let shared = (0..m)
                .filter(|&x| {
                    x != i
                        && x != j
                        && weights[members[i] * k + members[x]] > 0.0
                        && weights[members[j] * k + members[x]] > 0.0
                })
                .count();
            let better = match best_neg {
                None => true,
                Some((_, _, bw, bshared)) => w < bw - 1e-12 || ((w - bw).abs() <= 1e-12 && shared < bshared),
            };
            if better {
                best_neg = Some((i, j, w, shared));
            }
        }
    }
    if let Some((nu, nv, _, _)) = best_neg
        && !seeds.iter().any(|&(a, b)| (a == nu && b == nv) || (a == nv && b == nu))
    {
        seeds.push((nu, nv));
    }

    let mut best_cut = -1e-9_f64;
    let mut best_side: Option<Vec<u8>> = None;

    for (su, sv) in seeds {
        let u_node = members[su];
        let v_node = members[sv];
        let dist_u = if su == far_a { da.clone() } else { bfs_pos_distances(members, k, weights, su) };
        let dist_v = bfs_pos_distances(members, k, weights, sv);

        let mut side = vec![0u8; m];
        side[su] = 0;
        side[sv] = 1;
        let mut cnt0 = 1usize;
        let mut cnt1 = 1usize;
        for i in 0..m {
            if i == su || i == sv {
                continue;
            }
            let x = members[i];
            let wu = weights[x * k + u_node];
            let wv = weights[x * k + v_node];
            let go_zero = if (wu - wv).abs() > 1e-12 { wu > wv } else { dist_u[i] <= dist_v[i] };
            if go_zero {
                side[i] = 0;
                cnt0 += 1;
            } else {
                side[i] = 1;
                cnt1 += 1;
            }
        }

        // Greedy 2-way refinement minimizing cut(side 0, side 1)
        for _ in 0..16 {
            let mut improved = false;
            for i in 0..m {
                let cur = side[i];
                if (cur == 0 && cnt0 <= 1) || (cur == 1 && cnt1 <= 1) {
                    continue;
                }
                let x = members[i];
                let mut same_sum = 0.0_f64;
                let mut other_sum = 0.0_f64;
                for j in 0..m {
                    if j == i {
                        continue;
                    }
                    let w = weights[x * k + members[j]];
                    if side[j] == cur {
                        same_sum += w;
                    } else {
                        other_sum += w;
                    }
                }
                if other_sum - same_sum > 1e-9 {
                    side[i] = 1 - cur;
                    if cur == 0 {
                        cnt0 -= 1;
                        cnt1 += 1;
                    } else {
                        cnt1 -= 1;
                        cnt0 += 1;
                    }
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }

        let mut cut = 0.0_f64;
        for i in 0..m {
            if side[i] != 0 {
                continue;
            }
            for j in 0..m {
                if side[j] == 1 {
                    cut += weights[members[i] * k + members[j]];
                }
            }
        }
        if cut < best_cut {
            best_cut = cut;
            best_side = Some(side);
        }
    }

    let side = best_side?;
    let mut part0 = Vec::new();
    let mut part1 = Vec::new();
    for (i, &node) in members.iter().enumerate() {
        if side[i] == 0 {
            part0.push(node);
        } else {
            part1.push(node);
        }
    }
    Some((part0, part1))
}

fn refine_large_component_sparse(
    comp: &[u32],
    sparse_adj: Option<&SparseEdgeAdj>,
    local_cl: &[(usize, usize)],
    link_only_source_ids: Option<&[SourceId]>,
    cfg: &ClusterConfig,
) -> Vec<Vec<u32>> {
    const UNASSIGNED: u32 = u32::MAX;
    let k = comp.len();
    let mut node_to_local: FastMap<u32, usize> =
        FastMap::with_capacity_and_hasher(k, std::hash::BuildHasherDefault::default());
    for (i, &u) in comp.iter().enumerate() {
        node_to_local.insert(u, i);
    }

    // Build flat local CSR adjacency list from `sparse_adj` in O(|V| + |E_comp|)
    let mut csr_off = Vec::with_capacity(k + 1);
    let mut csr_nbrs: Vec<(usize, f32)> = Vec::new();
    csr_off.push(0);
    if let Some(adj) = sparse_adj {
        for &u in comp {
            if let Some(nbrs) = adj.by_node.get(&u) {
                for &(v_global, w) in nbrs {
                    if let Some(&v_local) = node_to_local.get(&v_global) {
                        csr_nbrs.push((v_local, w));
                    }
                }
            }
            csr_off.push(csr_nbrs.len());
        }
    } else {
        csr_off.resize(k + 1, 0);
    }

    // Adjacency list for local cannot-link edges: O(|CL_comp|)
    let mut cl_adj: Vec<Vec<usize>> = vec![Vec::new(); k];
    for &(i, j) in local_cl {
        cl_adj[i].push(j);
        cl_adj[j].push(i);
    }

    // Assign nodes greedily in O(|V| + |E_comp| + |CL_comp|) by visiting only clusters incident to `u`.
    let mut assigned = vec![UNASSIGNED; k];
    let mut clusters: Vec<Vec<u32>> = Vec::new();
    let mut cluster_sizes: Vec<usize> = Vec::new();
    // Optional per-cluster source counts for `link_only` mode (neutralizing same-source absent edges).
    let mut cluster_src_counts: Vec<FastMap<SourceId, usize>> = Vec::new();

    // Reusable per-step scratch buffers indexed by `cid` using generation stamps (zero O(#clusters) clears!).
    let mut stamp = 0u32;
    let mut touched_stamp: Vec<u32> = Vec::new();
    let mut forbidden_stamp: Vec<u32> = Vec::new();
    let mut edge_sum: Vec<f64> = Vec::new();
    let mut edge_cnt: Vec<usize> = Vec::new();
    let mut touched_cids: Vec<usize> = Vec::new();

    for u in 0..k {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            touched_stamp.fill(0);
            forbidden_stamp.fill(0);
            stamp = 1;
        }
        touched_cids.clear();

        // Mark clusters containing any cannot-link neighbor of `u` as forbidden in O(deg_CL(u))
        for &cl_v in &cl_adj[u] {
            let cid = assigned[cl_v];
            if cid != UNASSIGNED {
                forbidden_stamp[cid as usize] = stamp;
            }
        }

        let su = link_only_source_ids.and_then(|s| s.get(comp[u] as usize).copied());

        // Accumulate incident edges from `u` to already-assigned neighbors in O(deg(u))
        let start = csr_off[u];
        let end = csr_off[u + 1];
        for &(v, p) in &csr_nbrs[start..end] {
            let cid_u32 = assigned[v];
            if cid_u32 == UNASSIGNED {
                continue;
            }
            let cid = cid_u32 as usize;
            if forbidden_stamp[cid] == stamp {
                continue;
            }
            if touched_stamp[cid] != stamp {
                touched_stamp[cid] = stamp;
                edge_sum[cid] = 0.0;
                edge_cnt[cid] = 0;
                touched_cids.push(cid);
            }
            edge_sum[cid] += f64::from(p) - cfg.cut_threshold;
            if su.is_none() || link_only_source_ids.and_then(|s| s.get(comp[v] as usize).copied()) != su {
                edge_cnt[cid] += 1;
            }
        }

        let mut best_c: Option<usize> = None;
        let mut best_gain = 0.0_f64;
        for &cid in &touched_cids {
            let same_src = su.map_or(0, |s| cluster_src_counts.get(cid).and_then(|m| m.get(&s).copied()).unwrap_or(0));
            let missing = cluster_sizes[cid].saturating_sub(edge_cnt[cid]).saturating_sub(same_src);
            let gain = edge_sum[cid] - (missing as f64) * cfg.missing_edge_penalty;
            if gain > best_gain
                || (gain > 0.0 && gain.total_cmp(&best_gain).is_eq() && best_c.is_some_and(|bc| cid < bc))
            {
                best_gain = gain;
                best_c = Some(cid);
            }
        }

        if let Some(cid) = best_c {
            assigned[u] = cid as u32;
            clusters[cid].push(comp[u]);
            cluster_sizes[cid] += 1;
            if let Some(s) = su {
                *cluster_src_counts[cid].entry(s).or_insert(0) += 1;
            }
        } else {
            let new_cid = clusters.len();
            assigned[u] = new_cid as u32;
            clusters.push(vec![comp[u]]);
            cluster_sizes.push(1);
            touched_stamp.push(0);
            forbidden_stamp.push(0);
            edge_sum.push(0.0);
            edge_cnt.push(0);
            if link_only_source_ids.is_some() {
                let mut m = FastMap::default();
                if let Some(s) = su {
                    m.insert(s, 1);
                }
                cluster_src_counts.push(m);
            }
        }
    }

    clusters
}

/// Build canonical Golden Records for every cluster using per-column survivorship strategies.
#[must_use]
pub fn build_golden_records(
    table: &RecordTable,
    clusters: &ClusterResult,
    strategies: &HashMap<String, SurvivorshipStrategy>,
) -> Vec<GoldenRecord> {
    let c_count = clusters.cluster_count();
    let mut out = Vec::with_capacity(c_count);

    for cid_idx in 0..c_count {
        let cid = ClusterId(cid_idx as u32);
        let members = clusters.members_of(cid);
        let member_ids: Vec<String> = members.iter().map(|&r| table.record_key(r).to_string()).collect();

        // Precompute completeness if needed
        let most_complete_rec = members
            .iter()
            .copied()
            .max_by_key(|&r| (table.non_empty_count(r), std::cmp::Reverse(r.0)))
            .unwrap_or(members[0]);

        let mut fields = BTreeMap::new();
        let mut lineage = BTreeMap::new();

        for (col_idx, col_name) in table.column_names().iter().enumerate() {
            let strategy = strategies.get(col_name).cloned().unwrap_or_default();
            if let Some((val, src_rec)) = select_surviving_value(table, members, col_idx, most_complete_rec, &strategy)
            {
                fields.insert(col_name.clone(), val.to_string());
                lineage.insert(col_name.clone(), table.record_key(src_rec).to_string());
            }
        }

        out.push(GoldenRecord {
            cluster_id: cid.0,
            member_count: members.len(),
            member_ids,
            confidence: clusters.cluster_confidence[cid_idx],
            fields,
            lineage,
        });
    }
    out
}

fn select_surviving_value<'a>(
    table: &'a RecordTable,
    members: &[RecordId],
    col_idx: usize,
    most_complete: RecordId,
    strategy: &SurvivorshipStrategy,
) -> Option<(&'a str, RecordId)> {
    match strategy {
        SurvivorshipStrategy::First => {
            for &r in members {
                let v = table.get(r, col_idx);
                if !v.is_empty() {
                    return Some((v, r));
                }
            }
            None
        }
        SurvivorshipStrategy::Longest => {
            let mut best: Option<(&str, usize, RecordId)> = None;
            for &r in members {
                let v = table.get(r, col_idx);
                if v.is_empty() {
                    continue;
                }
                let chars = v.chars().count();
                if best.is_none_or(|(bv, bc, _)| chars > bc || (chars == bc && v.len() > bv.len())) {
                    best = Some((v, chars, r));
                }
            }
            best.map(|(v, _, r)| (v, r))
        }
        SurvivorshipStrategy::MostComplete => {
            let v = table.get(most_complete, col_idx);
            if !v.is_empty() {
                return Some((v, most_complete));
            }
            // Fallback to most complete member that has this field populated
            members
                .iter()
                .copied()
                .filter(|&r| !table.get(r, col_idx).is_empty())
                .max_by_key(|&r| (table.non_empty_count(r), std::cmp::Reverse(r.0)))
                .map(|r| (table.get(r, col_idx), r))
        }
        SurvivorshipStrategy::SourcePriority { sources } => {
            for src_name in sources {
                for &r in members {
                    if table.source_name(table.source_id(r)) == src_name {
                        let v = table.get(r, col_idx);
                        if !v.is_empty() {
                            return Some((v, r));
                        }
                    }
                }
            }
            // Fallback to first non-empty
            for &r in members {
                let v = table.get(r, col_idx);
                if !v.is_empty() {
                    return Some((v, r));
                }
            }
            None
        }
        SurvivorshipStrategy::MostFrequent => {
            let mut counts: HashMap<&str, (usize, RecordId)> = HashMap::new();
            for &r in members {
                let v = table.get(r, col_idx);
                if v.is_empty() {
                    continue;
                }
                counts.entry(v).and_modify(|(c, _)| *c += 1).or_insert((1, r));
            }
            counts
                .into_iter()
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(a: u32, b: u32, prob: f32, vetoed: bool) -> ScoredPair {
        ScoredPair { left: RecordId(a), right: RecordId(b), weight: 5.0, probability: prob, vetoed }
    }

    #[test]
    fn anti_chaining_splits_cannot_link_chain_a_b_c() {
        // A(0) -- B(1) (0.95), B(1) -- C(2) (0.95), but A(0) cannot-link C(2)!
        let pairs = vec![pair(0, 1, 0.95, false), pair(1, 2, 0.92, false), pair(0, 2, 0.0, true)];
        let res = cluster_records(3, &pairs, &[], &ClusterConfig::default());
        assert_ne!(
            res.record_to_cluster[0], res.record_to_cluster[2],
            "cannot-link pair (0, 2) must NEVER share a cluster"
        );
        assert_eq!(res.cluster_count(), 2);
        assert_eq!(res.summary.cannot_link_conflicts_resolved, 1);
    }

    #[test]
    fn anti_chaining_breaks_weak_bridge_between_two_cliques() {
        // Clique 1: {0, 1, 2} strong internal edges 0.98
        // Clique 2: {3, 4, 5} strong internal edges 0.98
        // Single bridge edge: (2, 3) = 0.86
        let pairs = vec![
            pair(0, 1, 0.98, false),
            pair(0, 2, 0.98, false),
            pair(1, 2, 0.98, false),
            pair(3, 4, 0.98, false),
            pair(3, 5, 0.98, false),
            pair(4, 5, 0.98, false),
            pair(2, 3, 0.86, false),
        ];
        let res = cluster_records(6, &pairs, &[], &ClusterConfig::default());
        assert_eq!(res.cluster_count(), 2, "weak bridge between two cliques must be split");
        assert_eq!(res.record_to_cluster[0], res.record_to_cluster[1]);
        assert_eq!(res.record_to_cluster[0], res.record_to_cluster[2]);
        assert_eq!(res.record_to_cluster[3], res.record_to_cluster[4]);
        assert_eq!(res.record_to_cluster[3], res.record_to_cluster[5]);
        assert_ne!(res.record_to_cluster[0], res.record_to_cluster[3]);
    }

    #[test]
    fn golden_record_survivorship_strategies_and_lineage() {
        let mut t = RecordTable::new(vec!["name".into(), "city".into(), "phone".into()]);
        let s_crm = t.intern_source("crm");
        let s_gov = t.intern_source("gov");
        t.push_row("rec_crm", s_crm, &["Nurlan", "Astana", "+77015551234"]);
        t.push_row("rec_gov", s_gov, &["Нұрлан Қайратұлы Ахметов", "Астана", ""]);

        let pairs = vec![pair(0, 1, 0.99, false)];
        let cl = cluster_records(2, &pairs, &[], &ClusterConfig::default());
        let mut strat = HashMap::new();
        strat.insert("name".into(), SurvivorshipStrategy::Longest);
        strat.insert("city".into(), SurvivorshipStrategy::SourcePriority { sources: vec!["gov".into(), "crm".into()] });
        let golden = build_golden_records(&t, &cl, &strat);
        assert_eq!(golden.len(), 1);
        assert_eq!(golden[0].fields.get("name").map(String::as_str), Some("Нұрлан Қайратұлы Ахметов"));
        assert_eq!(golden[0].lineage.get("name").map(String::as_str), Some("rec_gov"));
        assert_eq!(golden[0].fields.get("city").map(String::as_str), Some("Астана"));
        assert_eq!(golden[0].fields.get("phone").map(String::as_str), Some("+77015551234"));
        assert_eq!(golden[0].lineage.get("phone").map(String::as_str), Some("rec_crm"));
    }

    #[test]
    fn longest_survivorship_uses_unicode_char_count_not_utf8_bytes() {
        let mut t = RecordTable::new(vec!["name".into()]);
        let s = t.intern_source("crm");
        // 6 Cyrillic chars (12 UTF-8 bytes) vs 10 ASCII chars (10 UTF-8 bytes)
        t.push_row("cyr", s, &["Нұрлан"]);
        t.push_row("lat", s, &["Nurlan Akh"]);
        let cl = cluster_records(2, &[pair(0, 1, 0.99, false)], &[], &ClusterConfig::default());
        let mut strat = HashMap::new();
        strat.insert("name".into(), SurvivorshipStrategy::Longest);
        let golden = build_golden_records(&t, &cl, &strat);
        assert_eq!(golden[0].fields.get("name").map(String::as_str), Some("Nurlan Akh"));
    }

    #[test]
    fn anti_chaining_preserves_valid_3node_open_chain() {
        // A(0) -- B(1) (0.92), B(1) -- C(2) (0.92), absent (0, 2)
        let pairs = vec![pair(0, 1, 0.92, false), pair(1, 2, 0.92, false)];
        let res = cluster_records(3, &pairs, &[], &ClusterConfig::default());
        assert_eq!(res.cluster_count(), 1, "valid 3-node open chain must not be falsely split");
        assert_eq!(res.record_to_cluster[0], res.record_to_cluster[1]);
        assert_eq!(res.record_to_cluster[1], res.record_to_cluster[2]);
    }

    #[test]
    fn link_only_bipartite_star_not_split_by_missing_intra_source_edges() {
        // Source 0 record (0) matched to 5 records (1..=5) in Source 1; no intra-source (1..=5) edges exist.
        let sids = vec![SourceId(0), SourceId(1), SourceId(1), SourceId(1), SourceId(1), SourceId(1)];
        let pairs = vec![
            pair(0, 1, 0.92, false),
            pair(0, 2, 0.92, false),
            pair(0, 3, 0.92, false),
            pair(0, 4, 0.92, false),
            pair(0, 5, 0.92, false),
        ];
        let res = cluster_records_with_sources(6, &pairs, &[], Some(&sids), &ClusterConfig::default());
        assert_eq!(res.cluster_count(), 1, "LinkOnly 1-to-N bipartite star must stay intact");
        assert_eq!(res.summary.max_cluster_size, 6);
    }

    #[test]
    fn anti_chaining_splits_bridged_near_cliques_without_orphaning_or_wrong_seed() {
        // Case A: Near-clique {0, 1, 2} missing (0, 1) bridged to {3, 4, 5} via (2, 3) = 0.86.
        // Without post-split re-merging, node 1 gets stranded as a singleton.
        let pairs_a = vec![
            pair(0, 2, 0.98, false),
            pair(1, 2, 0.98, false),
            pair(3, 4, 0.98, false),
            pair(3, 5, 0.98, false),
            pair(4, 5, 0.98, false),
            pair(2, 3, 0.86, false),
        ];
        let res_a = cluster_records(6, &pairs_a, &[], &ClusterConfig::default());
        assert_eq!(res_a.cluster_count(), 2, "must split bridge and keep {{0,1,2}} intact without orphaning 1");
        assert_eq!(res_a.record_to_cluster[0], res_a.record_to_cluster[1]);
        assert_eq!(res_a.record_to_cluster[0], res_a.record_to_cluster[2]);
        assert_eq!(res_a.record_to_cluster[3], res_a.record_to_cluster[4]);
        assert_eq!(res_a.record_to_cluster[3], res_a.record_to_cluster[5]);
        assert_ne!(res_a.record_to_cluster[0], res_a.record_to_cluster[3]);

        // Case B: Near-clique {0, 1, 2, 6} missing only (0, 1) bridged to {3, 4, 5} via (2, 3) = 0.86.
        // A naive first-negative-pair seed picks (0, 1) inside clique 1 and fails to split the bridge.
        let pairs_b = vec![
            pair(0, 2, 0.98, false),
            pair(0, 6, 0.98, false),
            pair(1, 2, 0.98, false),
            pair(1, 6, 0.98, false),
            pair(2, 6, 0.98, false),
            pair(3, 4, 0.98, false),
            pair(3, 5, 0.98, false),
            pair(4, 5, 0.98, false),
            pair(2, 3, 0.86, false),
        ];
        let res_b = cluster_records(7, &pairs_b, &[], &ClusterConfig::default());
        assert_eq!(res_b.cluster_count(), 2, "must split bridge between {{0,1,2,6}} and {{3,4,5}}");
        assert_eq!(res_b.record_to_cluster[0], res_b.record_to_cluster[1]);
        assert_eq!(res_b.record_to_cluster[0], res_b.record_to_cluster[2]);
        assert_eq!(res_b.record_to_cluster[0], res_b.record_to_cluster[6]);
        assert_eq!(res_b.record_to_cluster[3], res_b.record_to_cluster[4]);
        assert_eq!(res_b.record_to_cluster[3], res_b.record_to_cluster[5]);
        assert_ne!(res_b.record_to_cluster[0], res_b.record_to_cluster[3]);

        // Case C: Two 4-cliques {0,1,2,3} and {4,5,6,7} joined by TWO parallel weak bridges (2,4) and (3,5).
        let mut pairs_c = Vec::new();
        for &(a, b) in &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7)]
        {
            pairs_c.push(pair(a, b, 0.98, false));
        }
        pairs_c.push(pair(2, 4, 0.86, false));
        pairs_c.push(pair(3, 5, 0.86, false));
        let res_c = cluster_records(8, &pairs_c, &[], &ClusterConfig::default());
        assert_eq!(res_c.cluster_count(), 2, "two parallel weak bridges between 4-cliques must be split");
        assert_ne!(res_c.record_to_cluster[0], res_c.record_to_cluster[4]);
    }

    #[test]
    fn large_6k_sparse_component_refines_linearly_and_respects_cannot_link() {
        // 1,500 4-cliques (= 6,000 nodes) chained into one giant 6K-node WCC component via weak bridges
        // plus hard cannot-link vetoes across every 10th clique.
        let num_cliques = 1_500u32;
        let n = (num_cliques * 4) as usize;
        let mut pairs = Vec::with_capacity(n * 2);
        let mut extra_cl = Vec::new();
        for c in 0..num_cliques {
            let base = c * 4;
            for i in 0..4u32 {
                for j in (i + 1)..4u32 {
                    pairs.push(pair(base + i, base + j, 0.98, false));
                }
            }
            if c + 1 < num_cliques {
                pairs.push(pair(base + 3, (c + 1) * 4, 0.86, false));
            }
            if c % 10 == 0 && c + 1 < num_cliques {
                extra_cl.push((RecordId(base), RecordId(base + 4)));
            }
        }
        let t0 = std::time::Instant::now();
        let res = cluster_records(n, &pairs, &extra_cl, &ClusterConfig::default());
        let elapsed = t0.elapsed();
        assert!(elapsed.as_secs_f64() < 5.0, "6K sparse component refinement took too long: {elapsed:?}");
        assert!(res.cluster_count() >= num_cliques as usize, "giant chain must split: {}", res.cluster_count());
        for &(a, b) in &extra_cl {
            assert_ne!(
                res.record_to_cluster[a.as_usize()],
                res.record_to_cluster[b.as_usize()],
                "cannot-link pair ({}, {}) must never co-cluster",
                a.0,
                b.0
            );
        }
    }
}
