//! WebAssembly (`wasm-bindgen`) zero-trust browser Entity Resolution engine.
//!
//! Runs 100% locally in the user's browser — zero PII leaves the client:
//! - Deduplicate CSV data directly in-browser (`dedupe_csv_json`) with auto or custom `model.toml`,
//!   returning cluster assignments, Golden Records CSV, and Waterfall explanations.
//! - Open an immutable `RMATCH01` byte buffer (`WasmRmatchIndex`) for sub-millisecond client-side
//!   entity matching with Waterfall explainability.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_core::model::{LinkMode, ModelSpec};
use rmatch_core::normalize::{NormalizeMode, normalize_value, validate_iin_bin};
use rmatch_core::pipeline::{RunOptions, run_resolution_with_norm, top_clusters_from_table};
use rmatch_core::scoring::{
    EmConfig, NormalizedColumns, explain_record_maps_tf, parse_record_json_map, train_em_with_norm,
};
use rmatch_core::storage::{ClusterId, RecordTable};
use wasm_bindgen::prelude::*;

/// Deduplicate an RFC-4180 CSV string 100% inside the browser and return JSON with summary,
/// top clusters, Waterfall explanations, and Golden Records CSV.
///
/// # Errors
///
/// Returns a [`JsValue`] error string if `model_toml` fails to parse or validate, `csv_text` is
/// empty or malformed, resolution fails, or JSON serialization fails.
#[wasm_bindgen]
pub fn dedupe_csv_json(csv_text: &str, model_toml: &str, run_em: bool) -> Result<String, JsValue> {
    let parsed_model = if model_toml.trim().is_empty() {
        None
    } else {
        Some(ModelSpec::from_toml_str(model_toml).map_err(|e| JsValue::from_str(&e.to_string()))?)
    };
    let id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());
    let table = parse_csv_to_table(csv_text, id_col).map_err(|e| JsValue::from_str(&e))?;
    let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    model.link_mode = LinkMode::Dedupe;
    model.validate().map_err(|e| JsValue::from_str(&e.to_string()))?;

    let norm_cols = NormalizedColumns::build(&table, &model);
    if run_em
        && table.len() >= 10
        && let Ok(tr) =
            train_em_with_norm(&table, &model, &norm_cols, &EmConfig { max_iters: 15, ..EmConfig::default() })
    {
        model = tr.trained_model;
    }

    let out = run_resolution_with_norm(
        &table,
        &model,
        &norm_cols,
        &RunOptions {
            memory_budget_mb: 128,
            force_external_spill: false,
            build_golden: true,
            max_report_waterfalls: 20,
        },
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let top_clusters = top_clusters_from_table(&table, &out.clusters, 50, 2);
    let golden_csv = format_golden_csv(table.column_names(), &out.golden_records);

    let payload = serde_json::json!({
        "summary": out.clusters.summary,
        "blocking": out.blocking_stats,
        "top_clusters": top_clusters,
        "waterfalls": out.sample_waterfalls,
        "golden_records": out.golden_records,
        "golden_csv": golden_csv,
        "diagnostics": model.diagnostics(),
    });
    serde_json::to_string(&payload).map_err(|e| JsValue::from_str(&e.to_string()))
}

fn resolve_preset(name: &str) -> Result<ModelSpec, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "person_global" | "person" => Ok(ModelSpec::default_person_global()),
        "person_kz" | "kz" => Ok(ModelSpec::default_person_kz()),
        "company" | "org" | "organization" => Ok(ModelSpec::default_company()),
        "product" | "sku" => Ok(ModelSpec::default_product()),
        other => {
            Err(format!("unknown preset '{other}': expected 'person_global', 'person_kz', 'company', or 'product'"))
        }
    }
}

/// Return a built-in domain preset model as JSON (`person_global`, `person_kz`, `company`, `product`).
///
/// # Errors
///
/// Returns a [`JsValue`] error string if `name` is not a recognized preset or JSON serialization fails.
#[wasm_bindgen]
pub fn preset_model_json(name: &str) -> Result<String, JsValue> {
    let spec = resolve_preset(name).map_err(|e| JsValue::from_str(&e))?;
    spec.to_json_string().map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Return a built-in domain preset model as TOML (`person_global`, `person_kz`, `company`, `product`).
///
/// # Errors
///
/// Returns a [`JsValue`] error string if `name` is not a recognized preset or TOML serialization fails.
#[wasm_bindgen]
pub fn preset_model_toml(name: &str) -> Result<String, JsValue> {
    let spec = resolve_preset(name).map_err(|e| JsValue::from_str(&e))?;
    spec.to_toml_string().map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Validate a `model.toml` string and return `ModelSpec::diagnostics()` as a JSON array of strings.
///
/// # Errors
///
/// Returns a [`JsValue`] error string if `model_toml` cannot be parsed or JSON serialization fails.
#[wasm_bindgen]
pub fn model_diagnostics_json(model_toml: &str) -> Result<String, JsValue> {
    let spec = ModelSpec::from_toml_str(model_toml).map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&spec.diagnostics()).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Normalize text in the browser using any `rmatch` normalizer (`none`, `lower_trim`, `ascii_fold`,
/// `kz_ru_lat`, `opf_strip`, `phonetic`, `name_tokens`, `phone`, `date`, `iin_bin`, `email`,
/// `id_alnum`, `alias_kz_ru_lat`).
///
/// # Errors
///
/// Returns a [`JsValue`] error string if `mode` is not a supported normalizer name.
#[wasm_bindgen]
pub fn normalize_text(mode: &str, input: &str) -> Result<String, JsValue> {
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
        other => return Err(JsValue::from_str(&format!("unknown normalize mode '{other}'"))),
    };
    Ok(normalize_value(input, m))
}

/// Validate a Kazakhstan 12-digit IIN/BIN and extract birth date / gender / kind as JSON.
#[must_use]
#[wasm_bindgen]
pub fn validate_iin_bin_json(input: &str) -> String {
    match validate_iin_bin(input) {
        Some(info) => serde_json::json!({ "valid": true, "info": info }).to_string(),
        None => serde_json::json!({ "valid": false, "info": null }).to_string(),
    }
}

/// Client-side handle over an `RMATCH01` binary index loaded from a `Uint8Array`.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmRmatchIndex {
    inner: RmatchIndex,
}

#[wasm_bindgen]
impl WasmRmatchIndex {
    /// Open an `RMATCH01` byte buffer with optional full CRC32C verification (zero extra section copies).
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if `bytes` is not a valid `RMATCH01` index or fails verification.
    #[wasm_bindgen(constructor)]
    pub fn from_bytes(bytes: &[u8], verify_full: bool) -> Result<Self, JsValue> {
        let mode = if verify_full { VerifyMode::Full } else { VerifyMode::Structural };
        let inner = RmatchIndex::open_shared(Arc::from(bytes), mode).map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self { inner })
    }

    #[must_use]
    #[wasm_bindgen(getter)]
    pub fn record_count(&self) -> u32 {
        self.inner.provenance.record_count
    }

    #[must_use]
    #[wasm_bindgen(getter)]
    pub fn cluster_count(&self) -> u32 {
        self.inner.provenance.cluster_count
    }

    /// Return provenance, model metadata, and cluster summary JSON.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if JSON serialization fails.
    pub fn stats_json(&self) -> Result<String, JsValue> {
        let obj = serde_json::json!({
            "provenance": self.inner.provenance,
            "model_name": self.inner.model.name,
            "columns": self.inner.column_names,
            "sources": self.inner.source_names,
            "cluster_summary": self.inner.metadata.cluster_summary,
        });
        serde_json::to_string(&obj).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Match an incoming JSON record string against the loaded `RMATCH01` index.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if `min_prob` is non-finite, `query_json` is invalid,
    /// or JSON serialization fails.
    pub fn match_json(&self, query_json: &str, top_k: usize, min_prob: f64) -> Result<String, JsValue> {
        self.match_grouped_json(query_json, top_k, min_prob, false)
    }

    /// Match an incoming JSON record string with optional cluster-level hit deduplication.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if `min_prob` is non-finite, `query_json` is invalid,
    /// or JSON serialization fails.
    pub fn match_grouped_json(
        &self,
        query_json: &str,
        top_k: usize,
        min_prob: f64,
        group_by_cluster: bool,
    ) -> Result<String, JsValue> {
        if !min_prob.is_finite() {
            return Err(JsValue::from_str("min_prob must be finite"));
        }
        let query = parse_record_json_map(query_json).map_err(|e| JsValue::from_str(&e))?;
        let resp =
            self.inner.match_record_grouped(&query, top_k.min(10_000), min_prob.clamp(0.0, 1.0), group_by_cluster);
        serde_json::to_string(&resp).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Return the largest resolved entity clusters as JSON.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if JSON serialization fails.
    pub fn top_clusters_json(&self, limit: usize, min_size: usize) -> Result<String, JsValue> {
        let clusters = self.inner.top_clusters(limit.min(10_000), min_size.max(1));
        serde_json::to_string(&clusters).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Return Waterfall explanation JSON for two indexed record keys or IDs.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if either key is not found, a record ID is out of range,
    /// or JSON serialization fails.
    pub fn explain_ids_json(&self, left_key: &str, right_key: &str) -> Result<String, JsValue> {
        let lid = self
            .inner
            .resolve_key(left_key)
            .ok_or_else(|| JsValue::from_str(&format!("left_key '{left_key}' not found")))?;
        let rid = self
            .inner
            .resolve_key(right_key)
            .ok_or_else(|| JsValue::from_str(&format!("right_key '{right_key}' not found")))?;
        let expl = self.inner.explain_ids(lid, rid).ok_or_else(|| JsValue::from_str("record id out of range"))?;
        serde_json::to_string(&expl).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Return Waterfall explanation JSON for two inline records using this index's model and TF table.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if either JSON record is invalid or JSON serialization fails.
    pub fn explain_records_json(&self, left_json: &str, right_json: &str) -> Result<String, JsValue> {
        let ma = parse_record_json_map(left_json).map_err(|e| JsValue::from_str(&e))?;
        let mb = parse_record_json_map(right_json).map_err(|e| JsValue::from_str(&e))?;
        let tf_refs = self.inner.tf_col_refs();
        let expl = explain_record_maps_tf(&self.inner.model, &tf_refs, "record_a", &ma, "record_b", &mb);
        serde_json::to_string(&expl).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Fetch an indexed source record and its cluster membership by key or numeric ID.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if `key_or_id` is not found, out of range, or JSON serialization fails.
    pub fn get_entity_json(&self, key_or_id: &str) -> Result<String, JsValue> {
        let rid = self
            .inner
            .resolve_key(key_or_id)
            .ok_or_else(|| JsValue::from_str(&format!("entity '{key_or_id}' not found")))?;
        let view = self.inner.get_entity(rid).ok_or_else(|| JsValue::from_str("entity out of range"))?;
        serde_json::to_string(&view).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Inspect a resolved cluster by `cluster_id`.
    ///
    /// # Errors
    ///
    /// Returns a [`JsValue`] error string if `cluster_id` does not exist or JSON serialization fails.
    pub fn cluster_json(&self, cluster_id: u32) -> Result<String, JsValue> {
        let view = self
            .inner
            .get_cluster(ClusterId(cluster_id))
            .ok_or_else(|| JsValue::from_str(&format!("cluster {cluster_id} not found")))?;
        serde_json::to_string(&view).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

fn disambiguate_column_names(columns: &mut [String]) {
    let mut reserved: HashSet<String> = columns.iter().cloned().collect();
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(columns.len());
    for col in columns.iter_mut() {
        if col.is_empty() {
            let mut idx = 1usize;
            let mut cand = format!("col_{idx}");
            while !reserved.insert(cand.clone()) {
                idx += 1;
                cand = format!("col_{idx}");
            }
            seen.insert(cand.clone(), 1);
            *col = cand;
            continue;
        }
        let count = seen.entry(col.clone()).or_insert(0);
        *count += 1;
        if *count > 1 {
            let base = col.clone();
            let mut suffix = *count;
            let mut cand = format!("{base}_{suffix}");
            while !reserved.insert(cand.clone()) {
                suffix += 1;
                cand = format!("{base}_{suffix}");
            }
            seen.insert(cand.clone(), 1);
            *col = cand;
        }
    }
}

fn parse_csv_to_table(input: &str, id_column: Option<&str>) -> Result<RecordTable, String> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if ch == '"' && field.is_empty() {
            in_quotes = true;
        } else if ch == ',' {
            row.push(std::mem::take(&mut field));
        } else if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else if ch == '\n' {
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else {
            field.push(ch);
        }
    }
    if in_quotes {
        return Err("CSV contains an unclosed quoted field at EOF".to_string());
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    let Some(header) = rows.first() else {
        return Err("empty CSV input".to_string());
    };
    let mut columns: Vec<String> = header.iter().map(|s| s.trim().to_string()).collect();
    if columns.is_empty() || columns.iter().all(String::is_empty) {
        return Err("CSV header has no non-empty column names".to_string());
    }
    disambiguate_column_names(&mut columns);
    let id_col = id_column.and_then(|name| columns.iter().position(|c| c == name)).or_else(|| {
        columns.iter().position(|c| matches!(c.to_ascii_lowercase().as_str(), "id" | "record_id" | "rec_id"))
    });

    let mut table = RecordTable::with_capacity(columns.clone(), rows.len().saturating_sub(1));
    let src = table.intern_source("browser");
    let mut refs: Vec<&str> = Vec::with_capacity(columns.len());
    for (idx, r) in rows.iter().skip(1).enumerate() {
        if r.is_empty() || (r.len() == 1 && r[0].trim().is_empty()) {
            continue;
        }
        refs.clear();
        for c in 0..columns.len() {
            refs.push(r.get(c).map_or("", String::as_str));
        }
        let key = id_col
            .and_then(|i| refs.get(i).copied())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("row_{idx}"), str::to_string);
        table.push_row(&key, src, &refs);
    }
    Ok(table)
}

fn format_golden_csv(columns: &[String], golden: &[rmatch_core::cluster::GoldenRecord]) -> String {
    use std::fmt::Write as _;
    let mut used: HashSet<String> =
        ["cluster_id", "member_count", "confidence"].into_iter().map(String::from).collect();
    let mut header_cols = Vec::with_capacity(columns.len());
    for c in columns {
        let mut cand = if used.contains(c) { format!("attr_{c}") } else { c.clone() };
        let mut n = 2usize;
        while used.contains(&cand) {
            cand = format!("attr_{c}_{n}");
            n += 1;
        }
        used.insert(cand.clone());
        header_cols.push(cand);
    }

    let mut out = String::new();
    out.push_str("cluster_id,member_count,confidence");
    for c in &header_cols {
        let _ = write!(out, ",{}", csv_esc(c));
    }
    out.push('\n');
    for g in golden {
        let _ = write!(out, "{},{},{:.4}", g.cluster_id, g.member_count, g.confidence);
        for c in columns {
            let v = g.fields.get(c).map_or("", String::as_str);
            let _ = write!(out, ",{}", csv_esc(v));
        }
        out.push('\n');
    }
    out
}

fn csv_esc(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_csv_dedupe_logic_works_on_native_test_runner() {
        let csv = "id,name,iin_bin,phone,city\n\
                   1,Нұрлан Ахметов,900514300121,+7 701 555 12 34,Астана\n\
                   2,Nurlan Akhmetov,900514300121,87015551234,Astana\n\
                   3,Алия Серикова,880220400551,+7 702 111 22 33,Алматы\n";
        let table = parse_csv_to_table(csv, Some("id")).unwrap();
        assert_eq!(table.len(), 3);
        let model = ModelSpec::auto_from_columns(table.column_names());
        let norm = NormalizedColumns::build(&table, &model);
        let res = run_resolution_with_norm(&table, &model, &norm, &RunOptions::default()).unwrap();
        assert_eq!(res.clusters.cluster_count(), 2);
        assert_eq!(top_clusters_from_table(&table, &res.clusters, 10, 2).len(), 1);
        assert_eq!(csv_esc("line1\rline2"), "\"line1\rline2\"");

        // Unclosed quote, empty header, duplicate column disambiguation
        assert!(parse_csv_to_table("id,name\n1,\"unclosed", Some("id")).is_err());
        assert!(parse_csv_to_table(",,\n1,2,3\n", None).is_err());
        let dup = parse_csv_to_table("id,name,name\n1,A,B\n", Some("id")).unwrap();
        assert_eq!(dup.column_names(), &["id", "name", "name_2"]);

        // Also test RMATCH01 open_shared + match_record_grouped + top_k=0 + presets
        let idx = RmatchIndex::build("wasm_test", &table, &model, &res.clusters, res.blocking_stats);
        let bytes = idx.to_bytes().unwrap();
        let opened = RmatchIndex::open_shared(Arc::from(bytes.as_slice()), VerifyMode::Full).unwrap();
        let q = parse_record_json_map(r#"{"name":"NURLAN AHMETOV","phone":87015551234,"iin_bin":null}"#).unwrap();
        let m = opened.match_record_grouped(&q, 5, 0.5, true);
        assert_eq!(m.hits.len(), 1);
        let m0 = opened.match_record_grouped(&q, 0, 0.0, true);
        assert!(m0.hits.is_empty());
        assert!(resolve_preset("company").is_ok());
        assert!(resolve_preset("invalid").is_err());
    }
}
