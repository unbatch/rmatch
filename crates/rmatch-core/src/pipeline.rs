//! High-level Entity Resolution pipeline orchestration, synthetic ground-truth benchmark
//! generation, accuracy (Precision / Recall / F1) evaluation, and self-contained HTML reporting.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt::Write as _;
use std::io;

use serde::{Deserialize, Serialize};

use crate::blocking::{BlockingConfig, BlockingStats, score_candidate_pairs_parallel};
use crate::cluster::{
    ClusterConfig, ClusterResult, ConflictKeyGroups, GoldenRecord, SourceLookup, afforest_wcc, build_golden_records,
    cluster_records_from_wcc,
};
use crate::hash::{FastMap, FastSet, fnv1a_64, splitmix64};
use crate::index::{ClusterView, EntityRecordView, RmatchIndex, compute_score_histogram};
use crate::model::{ComparatorKind, LinkMode, ModelSpec};
use crate::normalize::compute_iin_bin_check_digit;
use crate::scoring::{MatchExplanation, NormalizedColumns, ScoredPair, TfTable, evaluate_comparison_ext};
use crate::storage::{RecordId, RecordTable};

/// Options controlling a batch `dedupe` or `link` resolution run.
#[derive(Debug, Clone)]
pub struct RunOptions {
    pub memory_budget_mb: usize,
    pub force_external_spill: bool,
    pub build_golden: bool,
    pub max_report_waterfalls: usize,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self { memory_budget_mb: 512, force_external_spill: false, build_golden: true, max_report_waterfalls: 25 }
    }
}

/// Complete output of a batch Entity Resolution run.
#[derive(Debug)]
pub struct ResolutionOutput {
    pub blocking_stats: BlockingStats,
    /// All candidate pairs meeting `review_threshold` plus all `cannot-link` vetoed pairs.
    pub scored_pairs: Vec<ScoredPair>,
    pub clusters: ClusterResult,
    pub golden_records: Vec<GoldenRecord>,
    pub sample_waterfalls: Vec<MatchExplanation>,
    pub tf_table: TfTable,
}

/// Execute the complete batch Entity Resolution pipeline over `table` under `model`:
/// 1. Pre-normalize comparison columns & compute TF dictionaries.
/// 2. Bounded-RAM multi-pass blocking with canonical pass deduplication & skew guard.
/// 3. Streaming Fellegi-Sunter scoring with TF adjustment and `cannot-link` hard vetoes.
/// 4. Afforest WCC + local Anti-Chaining Correlation Clustering respecting `cannot-link`.
/// 5. Golden Record survivorship & sample Waterfall explainability.
///
/// # Errors
///
/// Returns [`std::io::ErrorKind::InvalidData`] if `model` fails validation, or an I/O error if
/// disk-spilled blocking fails.
pub fn run_resolution(table: &RecordTable, model: &ModelSpec, opts: &RunOptions) -> io::Result<ResolutionOutput> {
    model.validate()?;
    let norm_cols = NormalizedColumns::build(table, model);
    run_resolution_with_norm(table, model, &norm_cols, opts)
}

/// Same as [`run_resolution`], reusing pre-normalized comparison columns (e.g. after `train_em_with_norm`).
///
/// # Errors
///
/// Returns [`std::io::ErrorKind::InvalidData`] if `model` fails validation, or an I/O error if
/// disk-spilled blocking fails.
#[expect(
    clippy::too_many_lines,
    reason = "in-memory resolution pipeline orchestrates blocking, transitive cannot-links, clustering, and survivorship"
)]
pub fn run_resolution_with_norm(
    table: &RecordTable,
    model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    opts: &RunOptions,
) -> io::Result<ResolutionOutput> {
    model.validate()?;
    let tf_table = TfTable::build(norm_cols, model);

    let mut bcfg = BlockingConfig::default().with_memory_budget_mb(opts.memory_budget_mb);
    bcfg.link_mode = model.link_mode;
    bcfg.force_external_spill = opts.force_external_spill;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "review threshold in [0.0, 1.0] is stored as f32 for pair filtering"
    )]
    let review_f32 = model.review_threshold as f32;
    let (blocking_stats, scored_pairs) =
        score_candidate_pairs_parallel(table, model, norm_cols, &tf_table, &bcfg, review_f32)?;

    let ccfg = ClusterConfig {
        match_threshold: model.match_threshold,
        anti_chaining: model.anti_chaining,
        cut_threshold: model.anti_chaining_cut_threshold,
        missing_edge_penalty: model.anti_chaining_missing_edge_penalty,
    };
    let n = table.len();
    let mut match_edges: Vec<(RecordId, RecordId)> = Vec::new();
    let mut cannot_links: FastSet<(u32, u32)> = FastSet::default();
    for p in &scored_pairs {
        let (a, b) = if p.left < p.right { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
        if a == b || (b as usize) >= n {
            continue;
        }
        if p.vetoed {
            cannot_links.insert((a, b));
        } else if f64::from(p.probability) >= ccfg.match_threshold {
            match_edges.push((RecordId(a), RecordId(b)));
        }
    }
    let roots = if n > 0 { afforest_wcc(n, &match_edges) } else { Vec::new() };
    drop(match_edges);

    let comp_key_groups = detect_transitive_cannot_links_on_wcc(n, &roots, model, norm_cols, &mut cannot_links);
    let link_only_sources = if model.link_mode == LinkMode::LinkOnly {
        SourceLookup::SourceIds(table.source_ids())
    } else {
        SourceLookup::None
    };
    let clusters =
        cluster_records_from_wcc(n, &roots, &scored_pairs, &cannot_links, &comp_key_groups, link_only_sources, &ccfg);

    let golden_records =
        if opts.build_golden { build_golden_records(table, &clusters, &model.survivorship) } else { Vec::new() };

    // Select top sample pairs (up to min(5, max_report_waterfalls) vetoed + top non-vetoed) in O(P log K)
    // without allocating or sorting an O(P) index Vec.
    let mut sample_waterfalls = Vec::new();
    if opts.max_report_waterfalls > 0 && !scored_pairs.is_empty() {
        let veto_cap = opts.max_report_waterfalls.min(5);
        let non_veto_cap = opts.max_report_waterfalls;
        // Min-heaps keyed by `(prob_bits, Reverse(idx))` keep the highest-probability entries deterministically.
        let mut veto_heap: BinaryHeap<Reverse<(u32, Reverse<usize>)>> = BinaryHeap::with_capacity(veto_cap + 1);
        let mut match_heap: BinaryHeap<Reverse<(u32, Reverse<usize>)>> = BinaryHeap::with_capacity(non_veto_cap + 1);
        for (idx, sp) in scored_pairs.iter().enumerate() {
            let key = Reverse((sp.probability.to_bits(), Reverse(idx)));
            if sp.vetoed {
                if veto_cap > 0 {
                    if veto_heap.len() < veto_cap {
                        veto_heap.push(key);
                    } else if let Some(&top) = veto_heap.peek()
                        && key < top
                    {
                        veto_heap.pop();
                        veto_heap.push(key);
                    }
                }
            } else if match_heap.len() < non_veto_cap {
                match_heap.push(key);
            } else if let Some(&top) = match_heap.peek()
                && key < top
            {
                match_heap.pop();
                match_heap.push(key);
            }
        }
        let mut veto_picked: Vec<usize> = veto_heap.into_iter().map(|Reverse((_, Reverse(i)))| i).collect();
        veto_picked.sort_by(|&i, &j| {
            scored_pairs[j].probability.total_cmp(&scored_pairs[i].probability).then_with(|| i.cmp(&j))
        });
        let mut match_picked: Vec<usize> = match_heap.into_iter().map(|Reverse((_, Reverse(i)))| i).collect();
        match_picked.sort_by(|&i, &j| {
            scored_pairs[j].probability.total_cmp(&scored_pairs[i].probability).then_with(|| i.cmp(&j))
        });

        let mut picked = Vec::with_capacity(opts.max_report_waterfalls);
        for idx in veto_picked {
            if picked.len() < opts.max_report_waterfalls {
                picked.push(idx);
            }
        }
        for idx in match_picked {
            if picked.len() < opts.max_report_waterfalls {
                picked.push(idx);
            }
        }
        let col_indices: Vec<Option<usize>> = model.comparisons.iter().map(|c| table.column_index(&c.column)).collect();
        let n_comp = model.comparisons.len();
        for idx in picked {
            let sp = scored_pairs[idx];
            let mut ln = Vec::with_capacity(n_comp);
            let mut rn = Vec::with_capacity(n_comp);
            let mut lr = Vec::with_capacity(n_comp);
            let mut rr = Vec::with_capacity(n_comp);
            let mut ls = Vec::with_capacity(n_comp);
            let mut rs = Vec::with_capacity(n_comp);
            let tf_refs: Vec<Option<crate::scoring::TfColRef<'_>>> =
                (0..n_comp).map(|c| tf_table.per_comparison.get(c).map(crate::scoring::TfColRef::Map)).collect();
            for (c_idx, &ci_opt) in col_indices.iter().enumerate() {
                ln.push(norm_cols.get(c_idx, sp.left));
                rn.push(norm_cols.get(c_idx, sp.right));
                ls.push(norm_cols.get_swap(c_idx, sp.left));
                rs.push(norm_cols.get_swap(c_idx, sp.right));
                if let Some(ci) = ci_opt {
                    lr.push(table.get(sp.left, ci));
                    rr.push(table.get(sp.right, ci));
                } else {
                    lr.push(norm_cols.get(c_idx, sp.left));
                    rr.push(norm_cols.get(c_idx, sp.right));
                }
            }
            sample_waterfalls.push(crate::scoring::explain_pair_slices_ext(
                model,
                &tf_refs,
                table.record_key(sp.left),
                table.record_key(sp.right),
                &ln,
                &rn,
                &lr,
                &rr,
                &ls,
                &rs,
            ));
        }
    }

    Ok(ResolutionOutput { blocking_stats, scored_pairs, clusters, golden_records, sample_waterfalls, tf_table })
}

/// Inspect precomputed WCC components for hard `cannot-link` conflicts between pairs that were never
/// directly compared by blocking (e.g., transitive chain `A(IIN1) -- B(missing IIN) -- C(IIN2)`).
///
/// Uses O(k) `ConflictKeyGroups` for `IinBin`/`Exact` `cannot_link_on_mismatch` rules (avoiding quadratic
/// pair explosion on large components) and pairwise/representative checks for general level-based rules.
#[expect(clippy::cast_possible_truncation, reason = "record indices are bounded by u32 RecordId capacity")]
fn detect_transitive_cannot_links_on_wcc(
    n: usize,
    roots: &[u32],
    model: &ModelSpec,
    norm_cols: &NormalizedColumns,
    cannot_links: &mut FastSet<(u32, u32)>,
) -> FastMap<u32, ConflictKeyGroups> {
    let cl_rules: Vec<usize> = model
        .comparisons
        .iter()
        .enumerate()
        .filter(|(_, r)| r.cannot_link_on_mismatch || r.levels.iter().any(|l| l.cannot_link))
        .map(|(idx, _)| idx)
        .collect();
    if n < 2 || cl_rules.is_empty() || roots.len() != n {
        return FastMap::default();
    }

    let mut root_sizes = vec![0u32; n];
    for &r in roots {
        root_sizes[r as usize] += 1;
    }
    let mut comp_groups: FastMap<u32, Vec<u32>> = FastMap::default();
    for (rec, &root) in roots.iter().enumerate() {
        let sz = root_sizes[root as usize];
        if sz >= 2 {
            comp_groups.entry(root).or_insert_with(|| Vec::with_capacity(sz as usize)).push(rec as u32);
        }
    }

    let mut comp_key_groups: FastMap<u32, ConflictKeyGroups> = FastMap::default();
    for (root, members) in &comp_groups {
        if members.len() < 2 {
            continue;
        }
        for &c_idx in &cl_rules {
            let rule = &model.comparisons[c_idx];
            let validated_kind = rule.comparator.validated_id_kind();
            if rule.cannot_link_on_mismatch
                && rule.swap_column.is_none()
                && (validated_kind.is_some() || rule.comparator == ComparatorKind::Exact)
            {
                // O(k) fast path: store canonical value hashes per populated member instead of O(k^2) pairs.
                let mut populated: Vec<(u32, u64)> = Vec::new();
                let mut first_hash: Option<u64> = None;
                let mut has_conflict = false;
                for &rid in members {
                    let v = norm_cols.get(c_idx, RecordId(rid));
                    if v.is_empty() {
                        continue;
                    }
                    let h = if let Some(kind) = validated_kind {
                        match crate::validators::normalize_and_validate_id(kind, v) {
                            Some(canon) => fnv1a_64(canon.as_bytes()),
                            None => continue,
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
                    comp_key_groups.entry(*root).or_default().push(populated);
                }
            } else if rule.cannot_link_on_mismatch || rule.levels.iter().any(|l| l.cannot_link) {
                // Group identical normalized (+swap) values so distinct-value conflict checks scale cleanly
                // even when a WCC has > 512 records sharing a small set of dates/values.
                let mut by_val: FastMap<(&str, Option<&str>), Vec<u32>> = FastMap::default();
                for &rid in members {
                    let r = RecordId(rid);
                    let v = norm_cols.get(c_idx, r);
                    if !v.is_empty() {
                        by_val.entry((v, norm_cols.get_swap(c_idx, r))).or_default().push(rid);
                    }
                }
                let groups: Vec<_> = by_val.into_iter().collect();
                // Compare distinct value groups (capped at 4096 distinct values to guarantee bounded latency)
                let g_lim = groups.len().min(4096);
                for (gi, ((va, sa), rids_a)) in groups.iter().take(g_lim).enumerate() {
                    let rep_a = RecordId(rids_a[0]);
                    for ((vb, sb), rids_b) in groups.iter().take(g_lim).skip(gi + 1) {
                        let rep_b = RecordId(rids_b[0]);
                        if evaluate_comparison_ext(
                            rule,
                            va,
                            vb,
                            norm_cols.is_valid_iin(c_idx, rep_a),
                            norm_cols.is_valid_iin(c_idx, rep_b),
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
    comp_key_groups
}

/// Pairwise accuracy metrics evaluated against planted ground-truth entity labels.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AccuracyMetrics {
    pub true_positives: u64,
    pub false_positives: u64,
    pub false_negatives: u64,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

/// Evaluate pairwise clustering Precision, Recall, and F1 against ground-truth entity IDs (`truth[rec_id]`)
/// in `O(N)` time and memory using the exact cluster contingency table.
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "precision and recall ratios intentionally convert pair counts to f64")]
pub fn evaluate_cluster_accuracy(clusters: &ClusterResult, truth_entity_ids: &[u32]) -> AccuracyMetrics {
    let n = truth_entity_ids.len().min(clusters.record_to_cluster.len());
    let mut truth_counts: FastMap<u32, u64> = FastMap::default();
    let mut pred_counts: FastMap<u32, u64> = FastMap::default();
    let mut pair_counts: FastMap<(u32, u32), u64> = FastMap::default();

    for i in 0..n {
        let t = truth_entity_ids[i];
        let p = clusters.record_to_cluster[i].0;
        *truth_counts.entry(t).or_insert(0) += 1;
        *pred_counts.entry(p).or_insert(0) += 1;
        *pair_counts.entry((t, p)).or_insert(0) += 1;
    }

    let choose2 = |k: u64| k.saturating_mul(k.saturating_sub(1)) / 2;
    let total_true: u64 = truth_counts.values().copied().map(choose2).sum();
    let total_pred: u64 = pred_counts.values().copied().map(choose2).sum();
    let tp: u64 = pair_counts.values().copied().map(choose2).sum();
    let fp = total_pred.saturating_sub(tp);
    let fn_cnt = total_true.saturating_sub(tp);
    let precision = if tp + fp == 0 { 1.0 } else { tp as f64 / (tp + fp) as f64 };
    let recall = if tp + fn_cnt == 0 { 1.0 } else { tp as f64 / (tp + fn_cnt) as f64 };
    let f1 = if precision + recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) };

    AccuracyMetrics { true_positives: tp, false_positives: fp, false_negatives: fn_cnt, precision, recall, f1 }
}

/// Extract top-k clusters directly from a [`RecordTable`] and [`ClusterResult`] in `O(C log k)` without
/// building a throwaway [`RmatchIndex`].
#[must_use]
#[expect(clippy::cast_possible_truncation, reason = "cluster count is bounded by u32 ClusterId capacity")]
pub fn top_clusters_from_table(
    table: &RecordTable,
    clusters: &ClusterResult,
    limit: usize,
    min_size: usize,
) -> Vec<ClusterView> {
    if limit == 0 {
        return Vec::new();
    }
    let cap = limit.min(clusters.cluster_count());
    let mut heap: BinaryHeap<(Reverse<usize>, u32)> = BinaryHeap::with_capacity(cap.saturating_add(1));
    for cid in 0..clusters.cluster_count() {
        let sz = (clusters.cluster_off[cid + 1] - clusters.cluster_off[cid]) as usize;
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
    top.into_iter()
        .map(|(sz, cid)| {
            let conf = clusters.cluster_confidence[cid as usize];
            let members = clusters
                .members_of(crate::storage::ClusterId(cid))
                .iter()
                .map(|&rid| {
                    let mut attributes = BTreeMap::new();
                    for (ci, col_name) in table.column_names().iter().enumerate() {
                        let v = table.get(rid, ci);
                        if !v.is_empty() {
                            attributes.insert(col_name.clone(), v.to_string());
                        }
                    }
                    EntityRecordView {
                        record_id: rid.0,
                        record_key: table.record_key(rid).to_string(),
                        source: table.source_name(table.source_id(rid)).to_string(),
                        cluster_id: cid,
                        cluster_size: sz,
                        cluster_confidence: conf,
                        attributes,
                    }
                })
                .collect();
            ClusterView { cluster_id: cid, size: sz, confidence: conf, members }
        })
        .collect()
}

/// Deterministic synthetic KZ/RU/Latin dirty entity dataset generator with planted ground truth.
///
/// Generates `num_records` records containing realistic duplicates with:
/// - Kazakh Cyrillic <-> Russian Cyrillic <-> Qazaq Latin / SWIFT transliteration,
/// - Patronymics, swapped token order, occasional 1-char typos,
/// - Valid 12-digit Kazakhstan IINs (sometimes missing in noisy duplicates),
/// - Phone format variations (`+7 (701)...` vs `8701...`),
/// - Date format variations (`YYYY-MM-DD` vs `DD.MM.YYYY`),
/// - City spelling variants (`Астана` / `Astana`, `Алматы` / `Almaty`).
#[must_use]
#[expect(clippy::too_many_lines, reason = "synthetic benchmark generator embeds name tables and perturbation rules")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "synthetic PRNG indexing and date fields intentionally take low bits of splitmix64"
)]
pub fn generate_synthetic_kz_dataset(num_records: usize, seed: u64) -> (RecordTable, Vec<u32>) {
    const FIRST_CYR: &[&str] = &[
        "Нұрлан",
        "Әлібек",
        "Асқар",
        "Ержан",
        "Дәурен",
        "Бауыржан",
        "Тимур",
        "Марат",
        "Серік",
        "Қайрат",
        "Әлия",
        "Айгүл",
        "Динара",
        "Мадина",
        "Жанар",
        "Салтанат",
        "Аружан",
        "Гүлнар",
        "Әсем",
        "Қарлығаш",
    ];
    const FIRST_LAT: &[&str] = &[
        "Nurlan",
        "Alibek",
        "Askar",
        "Yerzhan",
        "Dauren",
        "Bauyrzhan",
        "Timur",
        "Marat",
        "Serik",
        "Kairat",
        "Aliya",
        "Aigul",
        "Dinara",
        "Madina",
        "Zhanar",
        "Saltanat",
        "Aruzhan",
        "Gulnar",
        "Asem",
        "Karlygash",
    ];
    const LAST_CYR: &[&str] = &[
        "Ахметов",
        "Сериков",
        "Сүлейменов",
        "Бекмұхамбетов",
        "Қасымов",
        "Нұрғалиев",
        "Төлегенов",
        "Омаров",
        "Жұмабаев",
        "Әбдірахманов",
        "Мұратов",
        "Байжанов",
        "Есенғалиев",
        "Сатыбалдиев",
        "Құрманғалиев",
        "Ибрагимов",
        "Досмұхамедов",
        "Тасмағамбетов",
        "Шаймерденов",
        "Кенжебаев",
    ];
    const LAST_LAT: &[&str] = &[
        "Akhmetov",
        "Serikov",
        "Suleimenov",
        "Bekmukhambetov",
        "Kasymov",
        "Nurgaliev",
        "Tolegenov",
        "Omarov",
        "Zhumabaev",
        "Abdrakhmanov",
        "Muratov",
        "Baizhanov",
        "Esengaliev",
        "Satybaldiev",
        "Kurmangaliev",
        "Ibragimov",
        "Dosmukhamedov",
        "Tasmagambetov",
        "Shaimerdenov",
        "Kenzhebaev",
    ];
    const CITIES: &[(&str, &str)] = &[
        ("Астана", "Astana"),
        ("Алматы", "Almaty"),
        ("Шымкент", "Shymkent"),
        ("Қарағанды", "Karaganda"),
        ("Атырау", "Atyrau"),
        ("Ақтөбе", "Aktobe"),
        ("Павлодар", "Pavlodar"),
        ("Өскемен", "Oskemen"),
    ];

    let mut table = RecordTable::with_capacity(
        vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()],
        num_records,
    );
    let s_crm = table.intern_source("crm");
    let s_erp = table.intern_source("erp");
    let mut truth = Vec::with_capacity(num_records);

    let mut rng = seed.wrapping_add(0x1234_5678);
    let mut entity_id = 0u32;

    while table.len() < num_records {
        rng = splitmix64(rng);
        let fi = (rng as usize) % FIRST_CYR.len();
        rng = splitmix64(rng);
        let li = (rng as usize) % LAST_CYR.len();
        rng = splitmix64(rng);
        let ci = (rng as usize) % CITIES.len();
        rng = splitmix64(rng);
        let year = 1965 + (rng % 38) as i32;
        let month = 1 + ((rng >> 8) as u8 % 12);
        let day = 1 + ((rng >> 16) as u8 % 28);
        let gender_digit = if fi < 10 {
            if year >= 2000 { 5 } else { 3 }
        } else if year >= 2000 {
            6
        } else {
            4
        };
        let seq = (entity_id % 9999) + 1;
        let prefix11 = format!("{:02}{:02}{:02}{}{:04}", year % 100, month, day, gender_digit, seq);
        let iin = compute_iin_bin_check_digit(&prefix11).map_or_else(String::new, |cd| format!("{prefix11}{cd}"));

        let op_code = [701u32, 702, 705, 707, 747, 777][(entity_id as usize) % 6];
        let p_mid = 100 + (entity_id * 37) % 899;
        let p_lo = 1000 + (entity_id * 113) % 8999;
        let phone_std = format!("+7 ({op_code}) {p_mid}-{p_lo}");
        let dob_iso = format!("{year:04}-{month:02}-{day:02}");
        let name_cyr = format!("{} {}", LAST_CYR[li], FIRST_CYR[fi]);

        let rec_idx = table.len();
        table.push_row(&format!("rec_{rec_idx}"), s_crm, &[&name_cyr, &iin, &dob_iso, &phone_std, CITIES[ci].0]);
        truth.push(entity_id);

        // ~40% of entities get 1 or 2 noisy duplicates (cross-script, swapped names, missing IIN, phone format change)
        rng = splitmix64(rng);
        let dup_roll = rng % 100;
        let dup_count = if dup_roll < 30 {
            1
        } else if dup_roll < 42 {
            2
        } else {
            0
        };

        for d in 0..dup_count {
            if table.len() >= num_records {
                break;
            }
            rng = splitmix64(rng);
            let dup_name = match (rng % 4) as u8 {
                0 => format!("{} {}", FIRST_LAT[fi], LAST_LAT[li]),
                1 => format!("{} {} Қайратұлы", LAST_CYR[li], FIRST_CYR[fi]),
                2 => format!("{} {}", LAST_LAT[li].to_uppercase(), FIRST_LAT[fi].to_uppercase()),
                _ => {
                    // Introduce a realistic single-character typo in Latin surname
                    let mut chars: Vec<char> = LAST_LAT[li].chars().collect();
                    if chars.len() > 4 {
                        chars.swap(2, 3);
                    }
                    let typo_last: String = chars.into_iter().collect();
                    format!("{} {typo_last}", FIRST_LAT[fi])
                }
            };
            // Drop IIN on half the duplicates so matching relies on cross-script name + dob + phone + city
            let dup_iin = if (rng >> 4).is_multiple_of(2) { "" } else { iin.as_str() };
            let dup_dob = if d == 0 { format!("{day:02}.{month:02}.{year:04}") } else { dob_iso.clone() };
            let dup_phone =
                if (rng >> 6).is_multiple_of(3) { String::new() } else { format!("8{op_code}{p_mid}{p_lo}") };
            let dup_city = if (rng >> 8).is_multiple_of(2) { CITIES[ci].1 } else { CITIES[ci].0 };
            let r_id = table.len();
            table.push_row(
                &format!("rec_{r_id}"),
                if d == 0 { s_erp } else { s_crm },
                &[&dup_name, dup_iin, &dup_dob, &dup_phone, dup_city],
            );
            truth.push(entity_id);
        }

        entity_id += 1;
    }

    (table, truth)
}

/// Render a self-contained, zero-CDN HTML report (air-gapped) with KPI cards, blocking breakdown,
/// probability histogram, top resolved clusters, and interactive Waterfall explainability charts.
#[must_use]
pub fn render_html_report(
    title: &str,
    model: &ModelSpec,
    blocking_stats: &BlockingStats,
    cluster_summary: &crate::cluster::ClusterSummary,
    scored_pairs: &[ScoredPair],
    waterfalls: &[MatchExplanation],
    top_clusters: &[ClusterView],
) -> String {
    let (hist, veto_count) = compute_score_histogram(scored_pairs);
    render_html_report_with_hist(
        title,
        model,
        blocking_stats,
        cluster_summary,
        hist,
        veto_count,
        waterfalls,
        top_clusters,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "self-contained HTML report template renders summary, histogram, and waterfalls"
)]
#[expect(clippy::too_many_arguments, reason = "internal report renderer takes pre-aggregated summary sections")]
fn render_html_report_with_hist(
    title: &str,
    model: &ModelSpec,
    blocking_stats: &BlockingStats,
    cluster_summary: &crate::cluster::ClusterSummary,
    hist: [u64; 10],
    veto_count: u64,
    waterfalls: &[MatchExplanation],
    top_clusters: &[ClusterView],
) -> String {
    let max_bin = hist.iter().copied().max().unwrap_or(1).max(1);

    let mut html = String::with_capacity(32 * 1024);
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — rmatch Entity Resolution Report</title>
<style>
:root {{
  --bg:#0d1117; --surface:#161b22; --surface2:#1f2630; --border:#30363d;
  --text:#e6edf3; --muted:#8b949e; --accent:#ff5a1f; --green:#3fb950; --red:#f85149; --amber:#d29922; --blue:#58a6ff;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
header {{ background:var(--surface); border-bottom:1px solid var(--border); padding:20px 28px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
header h1 {{ margin:0; font-size:20px; font-weight:700; letter-spacing:-0.02em; }}
.badge {{ background:rgba(255,90,31,0.16); color:var(--accent); border:1px solid rgba(255,90,31,0.4); border-radius:999px; padding:3px 10px; font-size:12px; font-weight:600; }}
main {{ max-width:1240px; margin:0 auto; padding:24px 28px 60px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin-bottom:24px; }}
.kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:16px; }}
.kpi .label {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
.kpi .val {{ font-size:26px; font-weight:700; margin-top:4px; }}
section {{ background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:20px; margin-bottom:20px; }}
h2 {{ margin:0 0 14px; font-size:16px; font-weight:600; color:var(--text); }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
th {{ color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; }}
.mono {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }}
.hist {{ display:flex; align-items:flex-end; gap:8px; height:140px; padding-top:16px; }}
.hist-bar-wrap {{ flex:1; display:flex; flex-direction:column; align-items:center; height:100%; justify-content:flex-end; }}
.hist-bar {{ width:100%; background:var(--accent); border-radius:4px 4px 0 0; min-height:2px; transition:opacity .15s; }}
.hist-cnt {{ font-size:11px; color:var(--muted); margin-bottom:4px; }}
.hist-lbl {{ font-size:11px; color:var(--muted); margin-top:6px; }}
.wf-card {{ background:var(--surface2); border:1px solid var(--border); border-radius:8px; padding:14px 16px; margin-bottom:12px; }}
.wf-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px; }}
.pill {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; text-transform:uppercase; }}
.pill-match {{ background:rgba(63,185,80,0.18); color:var(--green); }}
.pill-possible_match {{ background:rgba(210,153,34,0.18); color:var(--amber); }}
.pill-vetoed {{ background:rgba(248,81,73,0.18); color:var(--red); }}
.pill-non_match {{ background:rgba(139,148,158,0.18); color:var(--muted); }}
.wf-row {{ display:grid; grid-template-columns:130px 1fr 220px 82px; gap:10px; align-items:center; padding:4px 0; font-size:12px; border-top:1px solid rgba(48,54,61,0.5); }}
.bar-track {{ position:relative; height:14px; background:rgba(255,255,255,0.05); border-radius:3px; overflow:hidden; }}
.bar-mid {{ position:absolute; left:50%; top:0; bottom:0; width:1px; background:var(--border); }}
.bar-pos {{ position:absolute; left:50%; top:2px; bottom:2px; background:var(--green); border-radius:0 2px 2px 0; }}
.bar-neg {{ position:absolute; right:50%; top:2px; bottom:2px; background:var(--red); border-radius:2px 0 0 2px; }}
.cluster-card {{ background:var(--surface2); border:1px solid var(--border); border-radius:8px; padding:12px 14px; margin-bottom:10px; }}
.muted {{ color:var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>rmatch Report — {esc_title}</h1>
  <span class="badge">model: {model_name} · λ={lambda:.5} · match≥{mth:.2}</span>
</header>
<main>
<div class="kpis">
  <div class="kpi"><div class="label">Records</div><div class="val">{recs}</div></div>
  <div class="kpi"><div class="label">Resolved Entities</div><div class="val">{clusters}</div></div>
  <div class="kpi"><div class="label">Multi-Record Clusters</div><div class="val">{multi}</div></div>
  <div class="kpi"><div class="label">Max Cluster Size</div><div class="val">{max_sz}</div></div>
  <div class="kpi"><div class="label">Anti-Chaining Splits</div><div class="val">{splits}</div></div>
  <div class="kpi"><div class="label">Cannot-Link Vetoes</div><div class="val">{vetoes}</div></div>
</div>
"#,
        title = html_escape(title),
        esc_title = html_escape(title),
        model_name = html_escape(&model.name),
        lambda = model.prior_lambda,
        mth = model.match_threshold,
        recs = cluster_summary.record_count,
        clusters = cluster_summary.cluster_count,
        multi = cluster_summary.multi_record_clusters,
        max_sz = cluster_summary.max_cluster_size,
        splits = cluster_summary.anti_chaining_splits,
        vetoes = veto_count,
    );

    // Blocking table
    html.push_str("<section><h2>Blocking Pass Telemetry</h2><table><thead><tr><th>Pass</th><th>Blocks</th><th>Skew Skipped</th><th>Raw Pairs</th><th>Emitted (Dedup)</th><th>Spill</th></tr></thead><tbody>");
    for p in &blocking_stats.passes {
        let _ = write!(
            html,
            "<tr><td class='mono'>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            html_escape(&p.pass_name),
            p.blocks_total,
            p.blocks_skipped_skew,
            p.pairs_raw,
            p.pairs_emitted,
            if p.spilled_to_disk { format!("disk ({} parts)", p.spill_partitions) } else { "in-mem".to_string() },
        );
    }
    html.push_str("</tbody></table></section>");

    // Histogram
    html.push_str("<section><h2>Match Probability Distribution (Scored Non-Vetoed Pairs)</h2><div class='hist'>");
    for (bin, &cnt) in hist.iter().enumerate() {
        #[expect(clippy::cast_sign_loss, reason = "histogram bar percentage is non-negative in [0.0, 100.0]")]
        #[expect(clippy::cast_possible_truncation, reason = "histogram bar percentage is bounded in [0, 100]")]
        #[expect(clippy::cast_precision_loss, reason = "histogram bar percentage ratio intentionally uses f64")]
        let pct = ((cnt as f64 / max_bin as f64) * 100.0).round() as u32;
        let lbl = if bin == 9 { ".9–1.0".to_string() } else { format!(".{bin}–.{}", bin + 1) };
        let _ = write!(
            html,
            "<div class='hist-bar-wrap'><div class='hist-cnt'>{cnt}</div><div class='hist-bar' style='height:{pct}%'></div><div class='hist-lbl'>{lbl}</div></div>",
        );
    }
    html.push_str("</div></section>");

    // Waterfall charts
    html.push_str("<section><h2>Waterfall Explainability (Sample Pairs)</h2>");
    if waterfalls.is_empty() {
        html.push_str("<p class='muted'>No candidate pairs above review threshold.</p>");
    }
    for wf in waterfalls.iter().take(20) {
        let dec_str = match wf.decision {
            crate::scoring::MatchDecision::Match => "match",
            crate::scoring::MatchDecision::PossibleMatch => "possible_match",
            crate::scoring::MatchDecision::NonMatch => "non_match",
            crate::scoring::MatchDecision::Vetoed => "vetoed",
        };
        let _ = write!(
            html,
            "<div class='wf-card'><div class='wf-head'><div><strong class='mono'>{}</strong> ↔ <strong class='mono'>{}</strong></div><div><span class='pill pill-{dec_str}'>{dec_str}</span> <span class='mono'>p={:.4} (w={:+.2} bits)</span></div></div>",
            html_escape(&wf.left_id),
            html_escape(&wf.right_id),
            wf.match_probability,
            wf.match_weight,
        );
        if let Some(ref reason) = wf.veto_reason {
            let _ = write!(
                html,
                "<div class='muted' style='font-size:12px;margin-bottom:6px'>Veto reason: <code style='color:var(--red)'>{}</code></div>",
                html_escape(reason)
            );
        }
        // Prior row
        let prior_w = (wf.prior_log2_odds.abs() / 16.0 * 50.0).min(50.0);
        let prior_bar = if wf.prior_log2_odds >= 0.0 {
            format!("<div class='bar-pos' style='width:{prior_w:.1}%'></div>")
        } else {
            format!("<div class='bar-neg' style='width:{prior_w:.1}%'></div>")
        };
        let _ = write!(
            html,
            "<div class='wf-row'><span class='mono muted'>prior (λ)</span><span class='muted'>base prior odds</span><div class='bar-track'><div class='bar-mid'></div>{prior_bar}</div><span class='mono' style='text-align:right'>{:+.2}</span></div>",
            wf.prior_log2_odds
        );
        for st in &wf.steps {
            let bw = (st.bayes_factor_log2.abs() / 16.0 * 50.0).min(50.0);
            let bar = if st.bayes_factor_log2 >= 0.0 {
                format!("<div class='bar-pos' style='width:{bw:.1}%'></div>")
            } else {
                format!("<div class='bar-neg' style='width:{bw:.1}%'></div>")
            };
            let tf_note = if st.tf_adjustment_log2.abs() > 1e-4 {
                format!(" (TF {:+.2})", st.tf_adjustment_log2)
            } else {
                String::new()
            };
            let _ = write!(
                html,
                "<div class='wf-row'><span class='mono'>{}</span><span><code>{}</code> vs <code>{}</code> · <span class='muted'>{}</span>{}</span><div class='bar-track'><div class='bar-mid'></div>{bar}</div><span class='mono' style='text-align:right'>{:+.2}</span></div>",
                html_escape(&st.comparison),
                html_escape(&st.left_value),
                html_escape(&st.right_value),
                html_escape(&st.level_label),
                tf_note,
                st.bayes_factor_log2,
            );
        }
        html.push_str("</div>");
    }
    html.push_str("</section>");

    // Top Clusters Inspector
    html.push_str("<section><h2>Top Resolved Clusters</h2>");
    if top_clusters.is_empty() {
        html.push_str("<p class='muted'>No multi-record clusters found.</p>");
    }
    for cl in top_clusters.iter().take(20) {
        let _ = write!(
            html,
            "<div class='cluster-card'><div class='wf-head'><strong>Cluster #{}</strong><span class='muted'>{} records · confidence {:.3}</span></div><table><thead><tr><th>Record Key</th><th>Source</th><th>Attributes</th></tr></thead><tbody>",
            cl.cluster_id, cl.size, cl.confidence
        );
        for m in &cl.members {
            let attr_str: String = m.attributes.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" · ");
            let _ = write!(
                html,
                "<tr><td class='mono'>{}</td><td>{}</td><td>{}</td></tr>",
                html_escape(&m.record_key),
                html_escape(&m.source),
                html_escape(&attr_str),
            );
        }
        html.push_str("</tbody></table></div>");
    }
    html.push_str("</section></main></body></html>");
    html
}

/// Build an HTML report directly from an opened [`RmatchIndex`].
#[must_use]
pub fn render_html_report_from_index(index: &RmatchIndex) -> String {
    let top_clusters = index.top_clusters(20, 2);
    let mut waterfalls = Vec::new();
    for cl in &top_clusters {
        if cl.members.len() >= 2
            && let Some(wf) = index.explain_ids(RecordId(cl.members[0].record_id), RecordId(cl.members[1].record_id))
        {
            waterfalls.push(wf);
        }
    }
    render_html_report_with_hist(
        &index.provenance.dataset,
        &index.model,
        &index.metadata.blocking_stats,
        &index.metadata.cluster_summary,
        index.metadata.score_histogram,
        index.metadata.veto_count,
        &waterfalls,
        &top_clusters,
    )
}

/// Build an HTML report directly from disk-backed external-memory resolution outputs in bounded RAM
/// (`O(C log k)` top clusters + sample Waterfalls, zero full-table allocation).
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
#[must_use]
#[expect(clippy::cast_possible_truncation, reason = "cluster count is bounded by u32 ClusterId capacity")]
pub fn render_html_report_from_external(
    title: &str,
    store: &crate::external::ExternalRecordStore,
    model: &ModelSpec,
    out: &crate::external::ExternalResolutionOutput,
) -> String {
    let limit = 20usize;
    let c_count = out.clusters.cluster_count();
    let mut heap: BinaryHeap<(Reverse<usize>, u32)> = BinaryHeap::with_capacity(limit.min(c_count).saturating_add(1));
    for cid in 0..c_count {
        let sz = (out.clusters.cluster_off[cid + 1] - out.clusters.cluster_off[cid]) as usize;
        if sz < 2 {
            continue;
        }
        heap.push((Reverse(sz), cid as u32));
        if heap.len() > limit {
            heap.pop();
        }
    }
    let mut ranked: Vec<(usize, u32)> = heap.into_iter().map(|(Reverse(sz), cid)| (sz, cid)).collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut top_clusters = Vec::with_capacity(ranked.len());
    let mut waterfalls = Vec::with_capacity(ranked.len());
    let n_comp = model.comparisons.len();
    let col_indices: Vec<Option<usize>> = model.comparisons.iter().map(|c| store.column_index(&c.column)).collect();
    let tf_refs: Vec<Option<crate::scoring::TfColRef<'_>>> = (0..n_comp).map(|c| out.tf_dict.tf_col(c)).collect();

    for (_, cid_u32) in ranked {
        let cid = crate::storage::ClusterId(cid_u32);
        let members_raw = out.clusters.members_of(cid);
        let conf = out.clusters.cluster_confidence[cid_u32 as usize];
        let members: Vec<EntityRecordView> = members_raw
            .iter()
            .take(50)
            .map(|&r_u32| {
                let rid = RecordId(r_u32);
                let mut attributes = BTreeMap::new();
                for (ci, col_name) in store.column_names().iter().enumerate() {
                    let v = store.raw(rid, ci);
                    if !v.is_empty() {
                        attributes.insert(col_name.clone(), v.to_string());
                    }
                }
                EntityRecordView {
                    record_id: r_u32,
                    record_key: store.record_key(rid).to_string(),
                    source: store.source_name(store.source_id(rid)).to_string(),
                    cluster_id: cid_u32,
                    cluster_size: members_raw.len(),
                    cluster_confidence: conf,
                    attributes,
                }
            })
            .collect();
        if members_raw.len() >= 2 {
            let left = RecordId(members_raw[0]);
            let right = RecordId(members_raw[1]);
            let mut ln = Vec::with_capacity(n_comp);
            let mut rn = Vec::with_capacity(n_comp);
            let mut lr = Vec::with_capacity(n_comp);
            let mut rr = Vec::with_capacity(n_comp);
            let mut ls = Vec::with_capacity(n_comp);
            let mut rs = Vec::with_capacity(n_comp);
            for (c_idx, &ci_opt) in col_indices.iter().enumerate() {
                ln.push(store.norm(c_idx, left));
                rn.push(store.norm(c_idx, right));
                ls.push(store.swap(c_idx, left));
                rs.push(store.swap(c_idx, right));
                if let Some(ci) = ci_opt {
                    lr.push(store.raw(left, ci));
                    rr.push(store.raw(right, ci));
                } else {
                    lr.push(store.norm(c_idx, left));
                    rr.push(store.norm(c_idx, right));
                }
            }
            waterfalls.push(crate::scoring::explain_pair_slices_ext(
                model,
                &tf_refs,
                store.record_key(left),
                store.record_key(right),
                &ln,
                &rn,
                &lr,
                &rr,
                &ls,
                &rs,
            ));
        }
        top_clusters.push(ClusterView { cluster_id: cid_u32, size: members_raw.len(), confidence: conf, members });
    }

    render_html_report_with_hist(
        title,
        model,
        &out.blocking_stats,
        &out.clusters.summary,
        out.scored_pairs.score_histogram,
        out.scored_pairs.veto_count,
        &waterfalls,
        &top_clusters,
    )
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::{EmConfig, train_em};

    #[test]
    fn end_to_end_synthetic_kz_pipeline_achieves_high_f1_and_em_converges() {
        let (table, truth) = generate_synthetic_kz_dataset(400, 1337);
        let base_model = ModelSpec::default_person_kz();
        let trained = train_em(&table, &base_model, &EmConfig::default()).expect("EM training ok");
        assert!(trained.u_pairs_sampled > 1000);

        let res = run_resolution(&table, &trained.trained_model, &RunOptions::default()).expect("resolution ok");
        let acc = evaluate_cluster_accuracy(&res.clusters, &truth);
        assert!(
            acc.f1 >= 0.90,
            "expected F1 >= 0.90 on dirty KZ/RU/Lat dataset, got P={:.3} R={:.3} F1={:.3}",
            acc.precision,
            acc.recall,
            acc.f1
        );

        let index =
            RmatchIndex::build("synth_kz", &table, &trained.trained_model, &res.clusters, res.blocking_stats.clone());
        let html = render_html_report(
            "synth_kz",
            &trained.trained_model,
            &res.blocking_stats,
            &res.clusters.summary,
            &res.scored_pairs,
            &res.sample_waterfalls,
            &index.top_clusters(10, 2),
        );
        assert!(html.contains("rmatch Report"));
        assert!(html.contains("Waterfall Explainability"));
    }

    #[test]
    fn edge_cases_empty_single_and_all_null_tables_do_not_panic() {
        let model = ModelSpec::default_person_kz();

        // Empty table
        let empty =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let r_empty = run_resolution(&empty, &model, &RunOptions::default()).unwrap();
        assert_eq!(r_empty.clusters.cluster_count(), 0);
        let idx_empty = RmatchIndex::build("empty", &empty, &model, &r_empty.clusters, r_empty.blocking_stats);
        let bytes = idx_empty.to_bytes().unwrap();
        let reopened = RmatchIndex::open_bytes(&bytes, crate::index::VerifyMode::Full).unwrap();
        assert_eq!(reopened.record_count(), 0);
        assert!(reopened.match_record(&std::collections::HashMap::new(), 5, 0.0).hits.is_empty());

        // Single record with all empty values
        let mut single =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s0 = single.intern_source("s0");
        single.push_row("only", s0, &["", "", "", "", ""]);
        let r_single = run_resolution(&single, &model, &RunOptions::default()).unwrap();
        assert_eq!(r_single.clusters.cluster_count(), 1);
        let (rg_bytes, rg_stats) = crate::rgraph_export::build_rgraph01_bytes(
            "single",
            &single,
            &model,
            &r_single.clusters,
            &r_single.golden_records,
            &r_single.scored_pairs,
        )
        .unwrap();
        assert_eq!(&rg_bytes[0..8], b"RGRAPH01");
        assert_eq!(rg_stats.golden_entities, 1);
    }

    #[test]
    fn multi_page_fence_index_probe_across_1500_distinct_keys() {
        let (table, _) = generate_synthetic_kz_dataset(1500, 2026);
        let model = ModelSpec::default_person_kz();
        let res = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        let idx = RmatchIndex::build("fence_test", &table, &model, &res.clusters, res.blocking_stats);
        // Must have multiple 4 KiB page fences (> 512 distinct keys across passes)
        assert!(
            idx.provenance.fence_entries_total > model.blocking.len(),
            "expected multi-page fences, got {}",
            idx.provenance.fence_entries_total
        );
        let bytes = idx.to_bytes().unwrap();
        let opened = RmatchIndex::open_bytes(&bytes, crate::index::VerifyMode::Full).unwrap();
        // Probe records spanning first, middle, and last pages
        for &probe_id in &[0u32, 377, 750, 1123, 1499] {
            let q = table.row_map(RecordId(probe_id));
            let resp = opened.match_record(&q, 5, 0.8);
            assert!(
                resp.hits.iter().any(|h| h.record_id == probe_id),
                "fence lookup missed exact indexed record {probe_id}"
            );
        }
    }

    #[test]
    fn transitive_cannot_link_splits_unblocked_conflicting_iins() {
        // Construct a chain A -- B -- C where blocking ONLY pairs (A, B) via phone and (B, C) via dob,
        // never pairing (A, C) directly — yet A and C carry two DIFFERENT valid Kazakhstan IINs!
        let mut model = ModelSpec::default_person_kz();
        model.blocking = vec![
            crate::model::BlockingRule::Equi {
                name: "by_phone".into(),
                fields: vec![crate::model::BlockingField {
                    column: "phone".into(),
                    normalizer: crate::normalize::NormalizeMode::Phone,
                    prefix_len: None,
                    suffix_len: None,
                    stop_tokens: Vec::new(),
                }],
                max_block_size: 100,
            },
            crate::model::BlockingRule::Equi {
                name: "by_dob".into(),
                fields: vec![crate::model::BlockingField {
                    column: "dob".into(),
                    normalizer: crate::normalize::NormalizeMode::Date,
                    prefix_len: None,
                    suffix_len: None,
                    stop_tokens: Vec::new(),
                }],
                max_block_size: 100,
            },
        ];

        let iin_a = format!("90051430012{}", compute_iin_bin_check_digit("90051430012").unwrap());
        let iin_c = format!("90051430099{}", compute_iin_bin_check_digit("90051430099").unwrap());

        let mut table =
            RecordTable::new(vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()]);
        let s = table.intern_source("crm");
        // A shares phone with B, has different dob from C (so A and C are never blocked together!)
        table.push_row("rec_a", s, &["Нұрлан Ахметов", &iin_a, "1990-05-13", "+7 701 555 12 34", "Астана"]);
        // B bridges A (via phone) and C (via dob), missing IIN
        table.push_row("rec_b", s, &["Nurlan Akhmetov", "", "1990-05-14", "87015551234", "Astana"]);
        // C shares dob with B, different phone from A, different valid IIN from A!
        table.push_row("rec_c", s, &["NURLAN AKHMETOV", &iin_c, "1990-05-14", "+7 702 999 88 77", "Astana"]);

        let res = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        assert_ne!(
            res.clusters.record_to_cluster[0], res.clusters.record_to_cluster[2],
            "unblocked conflicting valid IINs A and C must NEVER be merged into the same cluster!"
        );
        assert!(res.clusters.summary.cannot_link_conflicts_resolved >= 1);
    }
}
