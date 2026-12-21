//! `PyO3` (`abi3-py39`) native extension module (`rmatch._rmatch`) with zero-copy Arrow C Data
//! Interface (`__arrow_c_stream__`) interop for `PyArrow`, Polars, and `DuckDB`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use arrow_array::array::{ArrayRef, BooleanArray, Float32Array, Float64Array, StringArray, UInt32Array};
use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rmatch_core::cluster::GoldenRecord;
use rmatch_core::index::{MatchResponse, RmatchIndex, VerifyMode};
use rmatch_core::model::{LinkMode, ModelSpec};
use rmatch_core::normalize::{NormalizeMode, normalize_value, validate_iin_bin};
use rmatch_core::pipeline::{RunOptions, run_resolution_with_norm};
use rmatch_core::rgraph_export::write_rgraph01;
use rmatch_core::scoring::{
    EmConfig, NormalizedColumns, explain_record_maps, explain_record_maps_tf, json_value_to_record_map,
    parse_record_json_map, train_em_with_norm,
};
use rmatch_core::storage::{ClusterId, RecordId, RecordTable};
use rmatch_io::append_record_batch;

type ResolutionCapsules<'py> = (Bound<'py, PyCapsule>, Bound<'py, PyCapsule>, Bound<'py, PyCapsule>, String);

enum NativeErr {
    Value(String),
    Io(String),
}

impl From<NativeErr> for PyErr {
    fn from(e: NativeErr) -> Self {
        match e {
            NativeErr::Value(s) => PyValueError::new_err(s),
            NativeErr::Io(s) => PyIOError::new_err(s),
        }
    }
}

fn parse_verify(mode: &str) -> PyResult<VerifyMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "structural" => Ok(VerifyMode::Structural),
        "full" => Ok(VerifyMode::Full),
        "header_only" => Ok(VerifyMode::HeaderOnly),
        other => Err(PyValueError::new_err(format!(
            "invalid verify_mode '{other}': expected 'structural', 'full', or 'header_only'"
        ))),
    }
}

/// Consume an Arrow C Data Interface `arrow_array_stream` `PyCapsule` directly into a `RecordTable`
/// (zero Python row loops; supports `PyArrow` `Table`/`RecordBatchReader`, Polars `DataFrame`, `DuckDB` Relation).
fn ingest_arrow_capsule(
    capsule: &Bound<'_, PyCapsule>,
    source_name: &str,
    id_column: Option<&str>,
) -> PyResult<RecordTable> {
    let ptr = capsule
        .pointer_checked(Some(c"arrow_array_stream"))
        .map_err(|e| PyValueError::new_err(format!("invalid Arrow stream PyCapsule: {e}")))?;
    let raw_ptr = ptr.as_ptr().cast::<FFI_ArrowArrayStream>();
    if !raw_ptr.is_aligned() {
        return Err(PyValueError::new_err("unaligned Arrow stream PyCapsule pointer"));
    }
    // SAFETY: `PyCapsule` owns a valid, non-null, properly aligned `FFI_ArrowArrayStream` exported via
    // `__arrow_c_stream__`. We swap it out into a Rust-owned `FFI_ArrowArrayStream` (setting capsule's
    // release=None) so the capsule destructor becomes a no-op and Rust owns stream teardown cleanly.
    let stream = unsafe { std::ptr::replace(raw_ptr, FFI_ArrowArrayStream::empty()) };
    let reader = RecordBatchStreamReader::try_new(stream)
        .map_err(|e| PyValueError::new_err(format!("RecordBatchStreamReader error: {e}")))?;

    let mut table = RecordTable::new(Vec::new());
    let src = table.intern_source(source_name);
    for batch_res in reader {
        let batch = batch_res.map_err(|e| PyIOError::new_err(format!("Arrow batch read error: {e}")))?;
        append_record_batch(&mut table, &batch, src, source_name, id_column)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
    }
    Ok(table)
}

/// Export a Rust `RecordBatch` as a zero-copy Arrow C Data Interface `arrow_array_stream` `PyCapsule`.
fn batch_to_arrow_capsule(py: Python<'_>, batch: RecordBatch) -> PyResult<Bound<'_, PyCapsule>> {
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
}

fn clusters_to_record_batch(
    table: &RecordTable,
    clusters: &rmatch_core::cluster::ClusterResult,
) -> Result<RecordBatch, String> {
    let n = u32::try_from(table.len()).map_err(|_| "record count exceeds u32::MAX".to_string())?;
    let rec_ids: Vec<u32> = (0..n).collect();
    let rec_keys: Vec<&str> = (0..n).map(|r| table.record_key(RecordId(r))).collect();
    let sources: Vec<&str> = (0..n).map(|r| table.source_name(table.source_id(RecordId(r)))).collect();
    let cids: Vec<u32> = clusters.record_to_cluster.iter().map(|c| c.0).collect();
    let csizes: Vec<u32> = clusters
        .record_to_cluster
        .iter()
        .map(|&c| u32::try_from(clusters.members_of(c).len()).map_err(|_| "cluster size exceeds u32::MAX".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let confs: Vec<f32> =
        clusters.record_to_cluster.iter().map(|&c| clusters.cluster_confidence[c.as_usize()]).collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("record_id", DataType::UInt32, false),
        Field::new("record_key", DataType::Utf8, false),
        Field::new("source", DataType::Utf8, false),
        Field::new("cluster_id", DataType::UInt32, false),
        Field::new("cluster_size", DataType::UInt32, false),
        Field::new("cluster_confidence", DataType::Float32, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt32Array::from(rec_ids)),
            Arc::new(StringArray::from(rec_keys)),
            Arc::new(StringArray::from(sources)),
            Arc::new(UInt32Array::from(cids)),
            Arc::new(UInt32Array::from(csizes)),
            Arc::new(Float32Array::from(confs)),
        ],
    )
    .map_err(|e| e.to_string())
}

fn pairs_to_record_batch(
    table: &RecordTable,
    pairs: &[rmatch_core::scoring::ScoredPair],
) -> Result<RecordBatch, String> {
    let left_ids: Vec<u32> = pairs.iter().map(|p| p.left.0).collect();
    let right_ids: Vec<u32> = pairs.iter().map(|p| p.right.0).collect();
    let left_keys: Vec<&str> = pairs.iter().map(|p| table.record_key(p.left)).collect();
    let right_keys: Vec<&str> = pairs.iter().map(|p| table.record_key(p.right)).collect();
    let weights: Vec<f32> = pairs.iter().map(|p| p.weight).collect();
    let probs: Vec<f32> = pairs.iter().map(|p| p.probability).collect();
    let vetoes: Vec<bool> = pairs.iter().map(|p| p.vetoed).collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("left_id", DataType::UInt32, false),
        Field::new("right_id", DataType::UInt32, false),
        Field::new("left_key", DataType::Utf8, false),
        Field::new("right_key", DataType::Utf8, false),
        Field::new("match_weight", DataType::Float32, false),
        Field::new("match_probability", DataType::Float32, false),
        Field::new("vetoed", DataType::Boolean, false),
    ]));
    RecordBatch::try_new(
        schema,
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
    .map_err(|e| e.to_string())
}

fn golden_to_record_batch(columns: &[String], golden: &[GoldenRecord]) -> Result<RecordBatch, String> {
    let mut fields = vec![
        Field::new("cluster_id", DataType::UInt32, false),
        Field::new("member_count", DataType::UInt32, false),
        Field::new("confidence", DataType::Float32, false),
    ];
    let mut used_names: HashSet<String> =
        ["cluster_id", "member_count", "confidence"].into_iter().map(str::to_string).collect();
    let mut out_cols: Vec<(&String, String)> = Vec::with_capacity(columns.len());
    for col in columns {
        let mut name = col.clone();
        while !used_names.insert(name.clone()) {
            name = format!("attr_{name}");
        }
        fields.push(Field::new(name.clone(), DataType::Utf8, false));
        out_cols.push((col, name));
    }

    let cids: Vec<u32> = golden.iter().map(|g| g.cluster_id).collect();
    let counts: Vec<u32> = golden
        .iter()
        .map(|g| u32::try_from(g.member_count).map_err(|_| "member count exceeds u32::MAX".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let confs: Vec<f32> = golden.iter().map(|g| g.confidence).collect();

    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(cids)),
        Arc::new(UInt32Array::from(counts)),
        Arc::new(Float32Array::from(confs)),
    ];
    for (orig_col, _) in &out_cols {
        let vals: Vec<&str> = golden.iter().map(|g| g.fields.get(*orig_col).map_or("", String::as_str)).collect();
        arrays.push(Arc::new(StringArray::from(vals)));
    }

    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, arrays).map_err(|e| e.to_string())
}

/// Zero-copy `RMATCH01` memory-mapped index handle for Python.
#[pyclass(name = "_NativeIndex", frozen)]
struct NativeIndex {
    inner: Arc<RmatchIndex>,
}

#[pymethods]
impl NativeIndex {
    #[staticmethod]
    #[pyo3(signature = (path, verify_mode = "structural"))]
    fn open(py: Python<'_>, path: &str, verify_mode: &str) -> PyResult<Self> {
        let mode = parse_verify(verify_mode)?;
        let p = path.to_string();
        let idx =
            py.detach(move || RmatchIndex::open(Path::new(&p), mode)).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(idx) })
    }

    #[staticmethod]
    #[pyo3(signature = (data, verify_mode = "structural"))]
    fn open_bytes(py: Python<'_>, data: &[u8], verify_mode: &str) -> PyResult<Self> {
        let mode = parse_verify(verify_mode)?;
        let shared: Arc<[u8]> = Arc::from(data);
        let idx =
            py.detach(move || RmatchIndex::open_shared(shared, mode)).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(idx) })
    }

    fn warm(&self, py: Python<'_>) {
        let idx = Arc::clone(&self.inner);
        py.detach(move || idx.warm());
    }

    fn warm_hybrid(&self, py: Python<'_>) {
        let idx = Arc::clone(&self.inner);
        py.detach(move || idx.warm_hybrid());
    }

    #[getter]
    fn record_count(&self) -> usize {
        self.inner.record_count()
    }

    #[getter]
    fn cluster_count(&self) -> usize {
        self.inner.cluster_count()
    }

    fn stats_json(&self) -> PyResult<String> {
        let obj = serde_json::json!({
            "provenance": self.inner.provenance,
            "model_name": self.inner.model.name,
            "columns": self.inner.column_names,
            "sources": self.inner.source_names,
            "cluster_summary": self.inner.metadata.cluster_summary,
        });
        serde_json::to_string(&obj).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (query_json, top_k = 10, min_probability = 0.5, group_by_cluster = false))]
    fn match_json(
        &self,
        py: Python<'_>,
        query_json: &str,
        top_k: usize,
        min_probability: f64,
        group_by_cluster: bool,
    ) -> PyResult<String> {
        if !min_probability.is_finite() {
            return Err(PyValueError::new_err("min_probability must be finite"));
        }
        let query =
            parse_record_json_map(query_json).map_err(|e| PyValueError::new_err(format!("invalid query JSON: {e}")))?;
        let idx = Arc::clone(&self.inner);
        let k = top_k.min(10_000);
        let min_p = min_probability.clamp(0.0, 1.0);
        py.detach(move || {
            let resp = idx.match_record_grouped(&query, k, min_p, group_by_cluster);
            serde_json::to_string(&resp).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (queries_json, top_k = 10, min_probability = 0.5, group_by_cluster = false))]
    fn match_batch_json(
        &self,
        py: Python<'_>,
        queries_json: &str,
        top_k: usize,
        min_probability: f64,
        group_by_cluster: bool,
    ) -> PyResult<String> {
        if !min_probability.is_finite() {
            return Err(PyValueError::new_err("min_probability must be finite"));
        }
        let raw_vals: Vec<serde_json::Value> = serde_json::from_str(queries_json)
            .map_err(|e| PyValueError::new_err(format!("invalid queries JSON array: {e}")))?;
        let mut queries: Vec<HashMap<String, String>> = Vec::with_capacity(raw_vals.len());
        for (i, v) in raw_vals.into_iter().enumerate() {
            let map = json_value_to_record_map(&v)
                .map_err(|e| PyValueError::new_err(format!("invalid query at index {i}: {e}")))?;
            queries.push(map);
        }
        let idx = Arc::clone(&self.inner);
        let k = top_k.min(10_000);
        let min_p = min_probability.clamp(0.0, 1.0);

        py.detach(move || {
            let responses: Vec<MatchResponse> = if queries.len() < 16 {
                queries.iter().map(|q| idx.match_record_grouped(q, k, min_p, group_by_cluster)).collect()
            } else {
                let threads =
                    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(queries.len());
                let chunk_size = queries.len().div_ceil(threads);
                let mut out: Vec<Vec<MatchResponse>> = vec![Vec::new(); threads];
                std::thread::scope(|s| {
                    for (t_idx, slot) in out.iter_mut().enumerate() {
                        let start = t_idx * chunk_size;
                        if start >= queries.len() {
                            continue;
                        }
                        let end = (start + chunk_size).min(queries.len());
                        let slice = &queries[start..end];
                        let idx_ref = &idx;
                        s.spawn(move || {
                            *slot = slice
                                .iter()
                                .map(|q| idx_ref.match_record_grouped(q, k, min_p, group_by_cluster))
                                .collect();
                        });
                    }
                });
                out.into_iter().flatten().collect()
            };
            serde_json::to_string(&responses).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (limit = 25, min_size = 2))]
    fn top_clusters_json(&self, py: Python<'_>, limit: usize, min_size: usize) -> PyResult<String> {
        let idx = Arc::clone(&self.inner);
        let lim = limit.clamp(1, 10_000);
        let ms = min_size.max(1);
        py.detach(move || {
            let clusters = idx.top_clusters(lim, ms);
            serde_json::to_string(&clusters).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    fn explain_ids_json(&self, py: Python<'_>, left_key: &str, right_key: &str) -> PyResult<String> {
        let idx = Arc::clone(&self.inner);
        let l = left_key.to_string();
        let r = right_key.to_string();
        py.detach(move || {
            let lid = idx.resolve_key(&l).ok_or_else(|| format!("left_key '{l}' not found"))?;
            let rid = idx.resolve_key(&r).ok_or_else(|| format!("right_key '{r}' not found"))?;
            let expl = idx.explain_ids(lid, rid).ok_or_else(|| "record id out of range".to_string())?;
            serde_json::to_string(&expl).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    #[expect(clippy::similar_names, reason = "record_a_json/record_b_json are public PyO3 keyword parameter names")]
    fn explain_records_json(&self, py: Python<'_>, record_a_json: &str, record_b_json: &str) -> PyResult<String> {
        let left = parse_record_json_map(record_a_json)
            .map_err(|e| PyValueError::new_err(format!("invalid record_a JSON: {e}")))?;
        let right = parse_record_json_map(record_b_json)
            .map_err(|e| PyValueError::new_err(format!("invalid record_b JSON: {e}")))?;
        let idx = Arc::clone(&self.inner);
        py.detach(move || {
            let tf_refs = idx.tf_col_refs();
            let expl = explain_record_maps_tf(&idx.model, &tf_refs, "record_a", &left, "record_b", &right);
            serde_json::to_string(&expl).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)
    }

    fn get_entity_json(&self, key_or_id: &str) -> PyResult<String> {
        let rid = self
            .inner
            .resolve_key(key_or_id)
            .ok_or_else(|| PyValueError::new_err(format!("entity '{key_or_id}' not found")))?;
        let view = self.inner.get_entity(rid).ok_or_else(|| PyValueError::new_err("entity out of range"))?;
        serde_json::to_string(&view).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn get_cluster_json(&self, cluster_id: u32) -> PyResult<String> {
        let view = self
            .inner
            .get_cluster(ClusterId(cluster_id))
            .ok_or_else(|| PyValueError::new_err(format!("cluster {cluster_id} not found")))?;
        serde_json::to_string(&view).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (stream_capsule, top_k = 10, min_probability = 0.5, group_by_cluster = false))]
    #[expect(
        clippy::too_many_lines,
        reason = "parallel Arrow C Stream batch matcher builds the 12-column hits RecordBatch"
    )]
    fn match_arrow_stream<'py>(
        &self,
        py: Python<'py>,
        stream_capsule: &Bound<'py, PyCapsule>,
        top_k: usize,
        min_probability: f64,
        group_by_cluster: bool,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if !min_probability.is_finite() || !(0.0..=1.0).contains(&min_probability) {
            return Err(PyValueError::new_err("min_probability must be finite and in [0.0, 1.0]"));
        }
        let query_table = ingest_arrow_capsule(stream_capsule, "query", self.inner.model.id_column.as_deref())?;
        let idx = Arc::clone(&self.inner);
        let k = top_k.min(10_000);
        let min_p = min_probability;

        let batch = py
            .detach(move || -> Result<RecordBatch, String> {
                let n = query_table.len();
                let mut queries: Vec<(u32, String, HashMap<String, String>)> = Vec::with_capacity(n);
                for r in 0..n {
                    let r_u32 = u32::try_from(r).map_err(|_| "query row index exceeds u32::MAX".to_string())?;
                    let rid = RecordId(r_u32);
                    queries.push((r_u32, query_table.record_key(rid).to_string(), query_table.row_map(rid)));
                }
                let responses: Vec<MatchResponse> = if queries.len() < 16 {
                    queries
                        .iter()
                        .map(|(_, _, qmap)| idx.match_record_grouped(qmap, k, min_p, group_by_cluster))
                        .collect()
                } else {
                    let threads =
                        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(queries.len());
                    let chunk_size = queries.len().div_ceil(threads);
                    let mut out: Vec<Vec<MatchResponse>> = vec![Vec::new(); threads];
                    std::thread::scope(|s| {
                        for (t_idx, slot) in out.iter_mut().enumerate() {
                            let start = t_idx * chunk_size;
                            if start >= queries.len() {
                                continue;
                            }
                            let end = (start + chunk_size).min(queries.len());
                            let slice = &queries[start..end];
                            let idx_ref = &idx;
                            s.spawn(move || {
                                *slot = slice
                                    .iter()
                                    .map(|(_, _, qmap)| idx_ref.match_record_grouped(qmap, k, min_p, group_by_cluster))
                                    .collect();
                            });
                        }
                    });
                    out.into_iter().flatten().collect()
                };

                let mut query_idx: Vec<u32> = Vec::new();
                let mut query_key: Vec<&str> = Vec::new();
                let mut rank: Vec<u32> = Vec::new();
                let mut record_id: Vec<u32> = Vec::new();
                let mut record_key: Vec<String> = Vec::new();
                let mut source: Vec<String> = Vec::new();
                let mut cluster_id: Vec<u32> = Vec::new();
                let mut cluster_size: Vec<u32> = Vec::new();
                let mut cluster_confidence: Vec<f32> = Vec::new();
                let mut match_weight: Vec<f64> = Vec::new();
                let mut match_probability: Vec<f64> = Vec::new();
                let mut decision: Vec<&str> = Vec::new();

                for ((qi, qk, _), resp) in queries.iter().zip(responses) {
                    for (r_idx, hit) in resp.hits.into_iter().enumerate() {
                        query_idx.push(*qi);
                        query_key.push(qk.as_str());
                        rank.push(u32::try_from(r_idx).unwrap_or(u32::MAX));
                        record_id.push(hit.record_id);
                        record_key.push(hit.record_key);
                        source.push(hit.source);
                        cluster_id.push(hit.cluster_id);
                        cluster_size.push(u32::try_from(hit.cluster_size).unwrap_or(u32::MAX));
                        cluster_confidence.push(hit.cluster_confidence);
                        match_weight.push(hit.match_weight);
                        match_probability.push(hit.match_probability);
                        decision.push(match hit.decision {
                            rmatch_core::scoring::MatchDecision::Match => "match",
                            rmatch_core::scoring::MatchDecision::PossibleMatch => "possible_match",
                            rmatch_core::scoring::MatchDecision::NonMatch => "non_match",
                            rmatch_core::scoring::MatchDecision::Vetoed => "vetoed",
                        });
                    }
                }

                let schema = Arc::new(Schema::new(vec![
                    Field::new("query_idx", DataType::UInt32, false),
                    Field::new("query_key", DataType::Utf8, false),
                    Field::new("rank", DataType::UInt32, false),
                    Field::new("record_id", DataType::UInt32, false),
                    Field::new("record_key", DataType::Utf8, false),
                    Field::new("source", DataType::Utf8, false),
                    Field::new("cluster_id", DataType::UInt32, false),
                    Field::new("cluster_size", DataType::UInt32, false),
                    Field::new("cluster_confidence", DataType::Float32, false),
                    Field::new("match_weight", DataType::Float64, false),
                    Field::new("match_probability", DataType::Float64, false),
                    Field::new("decision", DataType::Utf8, false),
                ]));
                let rk_refs: Vec<&str> = record_key.iter().map(String::as_str).collect();
                let src_refs: Vec<&str> = source.iter().map(String::as_str).collect();
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(query_idx)),
                        Arc::new(StringArray::from(query_key)),
                        Arc::new(UInt32Array::from(rank)),
                        Arc::new(UInt32Array::from(record_id)),
                        Arc::new(StringArray::from(rk_refs)),
                        Arc::new(StringArray::from(src_refs)),
                        Arc::new(UInt32Array::from(cluster_id)),
                        Arc::new(UInt32Array::from(cluster_size)),
                        Arc::new(Float32Array::from(cluster_confidence)),
                        Arc::new(Float64Array::from(match_weight)),
                        Arc::new(Float64Array::from(match_probability)),
                        Arc::new(StringArray::from(decision)),
                    ],
                )
                .map_err(|e| e.to_string())
            })
            .map_err(PyValueError::new_err)?;
        batch_to_arrow_capsule(py, batch)
    }
}

/// Deduplicate an Arrow C Stream `PyCapsule` and return `(clusters_capsule, pairs_capsule, golden_capsule, summary_json)`.
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "PyO3 keyword arguments mirror the public Python dedupe() API")]
#[pyo3(signature = (stream_capsule, model_toml = None, run_em = false, memory_budget_mb = 512, emit_rgraph_path = None, out_index_path = None, dataset = None, force_external_spill = false, build_golden = true))]
fn dedupe_arrow_stream<'py>(
    py: Python<'py>,
    stream_capsule: &Bound<'py, PyCapsule>,
    model_toml: Option<&str>,
    run_em: bool,
    memory_budget_mb: usize,
    emit_rgraph_path: Option<&str>,
    out_index_path: Option<&str>,
    dataset: Option<&str>,
    force_external_spill: bool,
    build_golden: bool,
) -> PyResult<ResolutionCapsules<'py>> {
    let parsed_model = match model_toml {
        Some(s) if !s.trim().is_empty() => {
            Some(ModelSpec::from_toml_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?)
        }
        _ => None,
    };
    let id_col = parsed_model.as_ref().and_then(|m| m.id_column.clone());
    let table = ingest_arrow_capsule(stream_capsule, "arrow", id_col.as_deref())?;
    let rgraph_p = emit_rgraph_path.map(str::to_string);
    let idx_p = out_index_path.map(str::to_string);
    let dataset_tag = dataset.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("arrow").to_string();

    let (cl_batch, pr_batch, gr_batch, summary_json) = py
        .detach(move || -> Result<(RecordBatch, RecordBatch, RecordBatch, String), NativeErr> {
            let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
            model.link_mode = LinkMode::Dedupe;
            model.validate().map_err(|e| NativeErr::Value(e.to_string()))?;
            let norm_cols = NormalizedColumns::build(&table, &model);
            if run_em {
                model = train_em_with_norm(
                    &table,
                    &model,
                    &norm_cols,
                    &EmConfig { memory_budget_mb, ..EmConfig::default() },
                )
                .map_err(|e| NativeErr::Io(e.to_string()))?
                .trained_model;
            }
            let need_golden = build_golden || rgraph_p.is_some();
            let out = run_resolution_with_norm(
                &table,
                &model,
                &norm_cols,
                &RunOptions {
                    memory_budget_mb,
                    force_external_spill,
                    build_golden: need_golden,
                    ..RunOptions::default()
                },
            )
            .map_err(|e| NativeErr::Io(e.to_string()))?;

            if let Some(ref p) = idx_p {
                let idx = RmatchIndex::build_with_parts(
                    &dataset_tag,
                    &table,
                    &model,
                    &norm_cols,
                    out.tf_table,
                    &out.clusters,
                    out.blocking_stats.clone(),
                    &out.scored_pairs,
                );
                idx.write_to_path(Path::new(p)).map_err(|e| NativeErr::Io(e.to_string()))?;
            }
            if let Some(ref p) = rgraph_p {
                write_rgraph01(
                    Path::new(p),
                    &dataset_tag,
                    &table,
                    &model,
                    &out.clusters,
                    &out.golden_records,
                    &out.scored_pairs,
                )
                .map_err(|e| NativeErr::Io(e.to_string()))?;
            }

            let cl_batch = clusters_to_record_batch(&table, &out.clusters).map_err(NativeErr::Value)?;
            let pr_batch = pairs_to_record_batch(&table, &out.scored_pairs).map_err(NativeErr::Value)?;
            let gr_batch =
                golden_to_record_batch(table.column_names(), &out.golden_records).map_err(NativeErr::Value)?;
            let summary = serde_json::json!({
                "cluster_summary": out.clusters.summary,
                "blocking_stats": out.blocking_stats,
                "pairs_kept": out.scored_pairs.len(),
                "golden_count": out.golden_records.len(),
                "diagnostics": model.diagnostics(),
            });
            Ok((cl_batch, pr_batch, gr_batch, summary.to_string()))
        })
        .map_err(PyErr::from)?;

    let cl_cap = batch_to_arrow_capsule(py, cl_batch)?;
    let pr_cap = batch_to_arrow_capsule(py, pr_batch)?;
    let gr_cap = batch_to_arrow_capsule(py, gr_batch)?;
    Ok((cl_cap, pr_cap, gr_cap, summary_json))
}

/// Link two Arrow-exporting Python objects (`left` and `right`) strictly across sources.
///
/// Calls `__arrow_c_stream__()` lazily one side at a time so two `DuckDB` relations sharing a
/// single connection never hold two concurrent open result streams.
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "PyO3 keyword arguments mirror the public Python link() API")]
#[pyo3(signature = (left_obj, right_obj, model_toml = None, run_em = false, memory_budget_mb = 512, emit_rgraph_path = None, out_index_path = None, dataset = None, force_external_spill = false, build_golden = true))]
fn link_arrow_streams<'py>(
    py: Python<'py>,
    left_obj: &Bound<'py, PyAny>,
    right_obj: &Bound<'py, PyAny>,
    model_toml: Option<&str>,
    run_em: bool,
    memory_budget_mb: usize,
    emit_rgraph_path: Option<&str>,
    out_index_path: Option<&str>,
    dataset: Option<&str>,
    force_external_spill: bool,
    build_golden: bool,
) -> PyResult<ResolutionCapsules<'py>> {
    let parsed_model = match model_toml {
        Some(s) if !s.trim().is_empty() => {
            Some(ModelSpec::from_toml_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?)
        }
        _ => None,
    };
    let id_col = parsed_model.as_ref().and_then(|m| m.id_column.clone());

    let left_cap_any = left_obj.call_method0("__arrow_c_stream__")?;
    let left_cap = left_cap_any.cast::<PyCapsule>()?;
    let mut table = ingest_arrow_capsule(left_cap, "left", id_col.as_deref())?;
    drop(left_cap_any);

    let right_cap_any = right_obj.call_method0("__arrow_c_stream__")?;
    let right_cap = right_cap_any.cast::<PyCapsule>()?;
    let right = ingest_arrow_capsule(right_cap, "right", id_col.as_deref())?;
    drop(right_cap_any);

    table.append_table(&right, "right");
    let rgraph_p = emit_rgraph_path.map(str::to_string);
    let idx_p = out_index_path.map(str::to_string);
    let dataset_tag = dataset.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("linked").to_string();

    let (cl_batch, pr_batch, gr_batch, summary_json) = py
        .detach(move || -> Result<(RecordBatch, RecordBatch, RecordBatch, String), NativeErr> {
            let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
            model.link_mode = LinkMode::LinkOnly;
            model.validate().map_err(|e| NativeErr::Value(e.to_string()))?;
            let norm_cols = NormalizedColumns::build(&table, &model);
            if run_em {
                model = train_em_with_norm(
                    &table,
                    &model,
                    &norm_cols,
                    &EmConfig { memory_budget_mb, ..EmConfig::default() },
                )
                .map_err(|e| NativeErr::Io(e.to_string()))?
                .trained_model;
            }
            let need_golden = build_golden || rgraph_p.is_some();
            let out = run_resolution_with_norm(
                &table,
                &model,
                &norm_cols,
                &RunOptions {
                    memory_budget_mb,
                    force_external_spill,
                    build_golden: need_golden,
                    ..RunOptions::default()
                },
            )
            .map_err(|e| NativeErr::Io(e.to_string()))?;
            if let Some(ref p) = idx_p {
                let idx = RmatchIndex::build_with_parts(
                    &dataset_tag,
                    &table,
                    &model,
                    &norm_cols,
                    out.tf_table,
                    &out.clusters,
                    out.blocking_stats.clone(),
                    &out.scored_pairs,
                );
                idx.write_to_path(Path::new(p)).map_err(|e| NativeErr::Io(e.to_string()))?;
            }
            if let Some(ref p) = rgraph_p {
                write_rgraph01(
                    Path::new(p),
                    &dataset_tag,
                    &table,
                    &model,
                    &out.clusters,
                    &out.golden_records,
                    &out.scored_pairs,
                )
                .map_err(|e| NativeErr::Io(e.to_string()))?;
            }
            let cl_batch = clusters_to_record_batch(&table, &out.clusters).map_err(NativeErr::Value)?;
            let pr_batch = pairs_to_record_batch(&table, &out.scored_pairs).map_err(NativeErr::Value)?;
            let gr_batch =
                golden_to_record_batch(table.column_names(), &out.golden_records).map_err(NativeErr::Value)?;
            let summary = serde_json::json!({
                "cluster_summary": out.clusters.summary,
                "blocking_stats": out.blocking_stats,
                "pairs_kept": out.scored_pairs.len(),
                "golden_count": out.golden_records.len(),
                "diagnostics": model.diagnostics(),
            });
            Ok((cl_batch, pr_batch, gr_batch, summary.to_string()))
        })
        .map_err(PyErr::from)?;

    let cl_cap = batch_to_arrow_capsule(py, cl_batch)?;
    let pr_cap = batch_to_arrow_capsule(py, pr_batch)?;
    let gr_cap = batch_to_arrow_capsule(py, gr_batch)?;
    Ok((cl_cap, pr_cap, gr_cap, summary_json))
}

/// Train Fellegi-Sunter `m`/`u` parameters via Multi-Pass Expectation-Maximization (unsupervised or semi-supervised).
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "PyO3 keyword arguments mirror the public Python train() API")]
#[pyo3(signature = (stream_capsule, model_toml = None, max_iters = 25, u_sample_pairs = 200_000, memory_budget_mb = 512, labeled_pairs_json = None, labeled_weight = 1.0))]
fn train_arrow_stream<'py>(
    py: Python<'py>,
    stream_capsule: &Bound<'py, PyCapsule>,
    model_toml: Option<&str>,
    max_iters: usize,
    u_sample_pairs: usize,
    memory_budget_mb: usize,
    labeled_pairs_json: Option<&str>,
    labeled_weight: f64,
) -> PyResult<String> {
    if !labeled_weight.is_finite() || labeled_weight <= 0.0 {
        return Err(PyValueError::new_err("labeled_weight must be finite and > 0"));
    }
    let parsed_model = match model_toml {
        Some(s) if !s.trim().is_empty() => {
            Some(ModelSpec::from_toml_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?)
        }
        _ => None,
    };
    let parsed_labels: Vec<(String, String, bool)> = match labeled_pairs_json {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| PyValueError::new_err(format!("invalid labeled_pairs JSON: {e}")))?
        }
        _ => Vec::new(),
    };
    let id_col = parsed_model.as_ref().and_then(|m| m.id_column.clone());
    let table = ingest_arrow_capsule(stream_capsule, "train", id_col.as_deref())?;

    py.detach(move || -> Result<String, NativeErr> {
        let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
        model.link_mode = LinkMode::Dedupe;
        model.validate().map_err(|e| NativeErr::Value(e.to_string()))?;

        let mut labeled_pairs = Vec::new();
        if !parsed_labels.is_empty() {
            let mut key_to_id: HashMap<&str, RecordId> = HashMap::with_capacity(table.len());
            let n_recs = u32::try_from(table.len())
                .map_err(|_| NativeErr::Value("table record count exceeds u32::MAX".to_string()))?;
            for r in 0..n_recs {
                let rid = RecordId(r);
                key_to_id.insert(table.record_key(rid), rid);
            }
            let resolve = |s: &str| -> Option<RecordId> {
                let t = s.trim();
                if let Some(&rid) = key_to_id.get(t) {
                    return Some(rid);
                }
                t.parse::<u32>().ok().filter(|&id| (id as usize) < table.len()).map(RecordId)
            };
            for (lk, rk, is_match) in &parsed_labels {
                if let (Some(l), Some(r)) = (resolve(lk), resolve(rk))
                    && l != r
                {
                    labeled_pairs.push((l, r, *is_match));
                }
            }
            if labeled_pairs.is_empty() {
                return Err(NativeErr::Value(format!(
                    "none of the {} labeled_pairs matched any record IDs in the training table",
                    parsed_labels.len()
                )));
            }
        }

        let norm_cols = NormalizedColumns::build(&table, &model);
        let cfg = EmConfig {
            max_iters: max_iters.max(1),
            u_sample_pairs: u_sample_pairs.max(100),
            memory_budget_mb,
            labeled_pairs,
            labeled_weight,
            ..EmConfig::default()
        };
        let report = train_em_with_norm(&table, &model, &norm_cols, &cfg).map_err(|e| NativeErr::Io(e.to_string()))?;
        let trained_toml = report.trained_model.to_toml_string().map_err(|e| NativeErr::Io(e.to_string()))?;
        let out = serde_json::json!({
            "trained_model_toml": trained_toml,
            "trained_model": report.trained_model,
            "u_pairs_sampled": report.u_pairs_sampled,
            "passes": report.passes,
            "validation_f1": report.validation_f1,
            "calibrated_threshold": report.calibrated_threshold,
            "diagnostics": report.trained_model.diagnostics(),
        });
        serde_json::to_string(&out).map_err(|e| NativeErr::Value(e.to_string()))
    })
    .map_err(PyErr::from)
}

/// Explain a pairwise match decision between two JSON record objects with full Fellegi-Sunter Waterfall breakdown.
#[pyfunction]
#[expect(clippy::similar_names, reason = "record_a_json/record_b_json are public PyO3 keyword parameter names")]
#[pyo3(signature = (record_a_json, record_b_json, model_toml = None))]
fn explain_records_json(record_a_json: &str, record_b_json: &str, model_toml: Option<&str>) -> PyResult<String> {
    let left = parse_record_json_map(record_a_json)
        .map_err(|e| PyValueError::new_err(format!("invalid record_a JSON: {e}")))?;
    let right = parse_record_json_map(record_b_json)
        .map_err(|e| PyValueError::new_err(format!("invalid record_b JSON: {e}")))?;
    let model = match model_toml {
        Some(s) if !s.trim().is_empty() => {
            ModelSpec::from_toml_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?
        }
        _ => {
            let mut cols: Vec<String> = left.keys().chain(right.keys()).cloned().collect();
            cols.sort();
            cols.dedup();
            ModelSpec::auto_from_columns(&cols)
        }
    };
    let expl = explain_record_maps(&model, None, "record_a", &left, "record_b", &right);
    serde_json::to_string(&expl).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn preset_model_json(name: &str) -> PyResult<String> {
    let spec = match name.trim().to_ascii_lowercase().as_str() {
        "person_global" | "person" => ModelSpec::default_person_global(),
        "person_kz" | "kz" => ModelSpec::default_person_kz(),
        "company" | "org" | "organization" => ModelSpec::default_company(),
        "product" | "sku" => ModelSpec::default_product(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown preset '{other}': expected 'person_global', 'person_kz', 'company', or 'product'"
            )));
        }
    };
    spec.to_json_string().map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn model_json_to_toml(model_json: &str) -> PyResult<String> {
    let spec = ModelSpec::from_json_str(model_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    spec.to_toml_string().map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn model_toml_to_json(model_toml: &str) -> PyResult<String> {
    let spec = ModelSpec::from_toml_str(model_toml).map_err(|e| PyValueError::new_err(e.to_string()))?;
    spec.to_json_string().map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn model_diagnostics(model_toml: &str) -> PyResult<Vec<String>> {
    let spec = ModelSpec::from_toml_str(model_toml).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(spec.diagnostics())
}

#[pyfunction]
fn normalize_text(mode: &str, input: &str) -> PyResult<String> {
    let m = match mode.trim().to_ascii_lowercase().as_str() {
        "none" => NormalizeMode::None,
        "lower_trim" => NormalizeMode::LowerTrim,
        "ascii_fold" => NormalizeMode::AsciiFold,
        "kz_ru_lat" => NormalizeMode::KzRuLat,
        "phonetic" => NormalizeMode::Phonetic,
        "opf_strip" => NormalizeMode::OpfStrip,
        "name_tokens" => NormalizeMode::NameTokens,
        "phone" => NormalizeMode::Phone,
        "date" => NormalizeMode::Date,
        "iin_bin" => NormalizeMode::IinBin,
        "email" => NormalizeMode::Email,
        "id_alnum" => NormalizeMode::IdAlnum,
        "alias_kz_ru_lat" => NormalizeMode::AliasKzRuLat,
        "digits" => NormalizeMode::Digits,
        "arabic_lat" => NormalizeMode::ArabicLat,
        "greek_lat" => NormalizeMode::GreekLat,
        "cjk_lat" => NormalizeMode::CjkLat,
        "unicode_translit" => NormalizeMode::UnicodeTranslit,
        other => return Err(PyValueError::new_err(format!("unknown normalize mode '{other}'"))),
    };
    Ok(normalize_value(input, m))
}

#[pyfunction]
fn validate_id(kind: &str, input: &str) -> PyResult<bool> {
    use rmatch_core::validators::ValidatedIdKind;
    let k = match kind.trim().to_ascii_lowercase().as_str() {
        "kz_iin_bin" | "iin_bin" | "iin" | "bin" => ValidatedIdKind::KzIinBin,
        "ru_inn" | "inn" => ValidatedIdKind::RuInn,
        "ru_ogrn" | "ogrn" | "ogrnip" => ValidatedIdKind::RuOgrn,
        "ua_edrpou" | "edrpou" => ValidatedIdKind::UaEdrpou,
        "ua_rnokpp" | "rnokpp" => ValidatedIdKind::UaRnokpp,
        "eu_vat" | "vat" => ValidatedIdKind::EuVat,
        "lei" => ValidatedIdKind::Lei,
        "iban" => ValidatedIdKind::Iban,
        "bic" | "swift" => ValidatedIdKind::Bic,
        other => return Err(PyValueError::new_err(format!("unknown validator kind '{other}'"))),
    };
    Ok(rmatch_core::validators::validate_id(k, input))
}

#[pyfunction]
fn validate_iin_bin_json(input: &str) -> String {
    match validate_iin_bin(input) {
        Some(info) => serde_json::json!({ "valid": true, "info": info }).to_string(),
        None => serde_json::json!({ "valid": false, "info": null }).to_string(),
    }
}

#[pymodule(name = "_rmatch")]
fn rmatch_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<NativeIndex>()?;
    m.add_function(wrap_pyfunction!(dedupe_arrow_stream, m)?)?;
    m.add_function(wrap_pyfunction!(link_arrow_streams, m)?)?;
    m.add_function(wrap_pyfunction!(train_arrow_stream, m)?)?;
    m.add_function(wrap_pyfunction!(explain_records_json, m)?)?;
    m.add_function(wrap_pyfunction!(preset_model_json, m)?)?;
    m.add_function(wrap_pyfunction!(model_json_to_toml, m)?)?;
    m.add_function(wrap_pyfunction!(model_toml_to_json, m)?)?;
    m.add_function(wrap_pyfunction!(model_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_text, m)?)?;
    m.add_function(wrap_pyfunction!(validate_id, m)?)?;
    m.add_function(wrap_pyfunction!(validate_iin_bin_json, m)?)?;
    Ok(())
}
