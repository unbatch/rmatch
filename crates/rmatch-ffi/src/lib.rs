//! Flat C-ABI (`cdylib`) over `rmatch-core` for C, C++, Go (`syscall.LazyDLL` / `cgo`), and other FFI callers.

#![allow(unsafe_code, clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use rmatch_core::index::{MatchResponse, RmatchIndex, VerifyMode};
use rmatch_core::normalize::{NormalizeMode, normalize_value, validate_iin_bin};
use rmatch_core::scoring::{explain_record_maps_tf, json_value_to_record_map, parse_record_json_map};
use rmatch_core::storage::ClusterId;

/// ABI version returned by [`rmatch_abi_version`].
pub const RMATCH_ABI_VERSION: u32 = 1;

thread_local! {
    #[allow(clippy::missing_const_for_thread_local)]
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(cs));
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
}

fn to_owned_cstr(s: &str) -> *mut c_char {
    let clean = s.replace('\0', " ");
    match CString::new(clean) {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            set_last_error(format!("CString error: {e}"));
            ptr::null_mut()
        }
    }
}

unsafe fn read_cstr<'a>(p: *const c_char, label: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("null pointer for {label}"));
    }
    // SAFETY: caller guarantees valid null-terminated UTF-8 C string.
    unsafe { CStr::from_ptr(p) }.to_str().map_err(|e| format!("invalid UTF-8 for {label}: {e}"))
}

fn parse_verify_mode(v: u32) -> Result<VerifyMode, String> {
    match v {
        0 => Ok(VerifyMode::Structural),
        1 => Ok(VerifyMode::Full),
        2 => Ok(VerifyMode::HeaderOnly),
        other => Err(format!("invalid verify_mode {other} (expected 0, 1, or 2)")),
    }
}

/// Opaque FFI handle owning a zero-copy [`RmatchIndex`].
#[derive(Debug)]
pub struct RmatchIndexHandle {
    index: RmatchIndex,
}

#[unsafe(no_mangle)]
pub extern "C" fn rmatch_abi_version() -> u32 {
    RMATCH_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn rmatch_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
        Some(cs) => cs.as_ptr(),
        None => ptr::null(),
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: `ptr` must have been allocated by `CString::into_raw` inside this library.
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_open(path: *const c_char, verify_mode: u32) -> *mut RmatchIndexHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<RmatchIndexHandle, String> {
        let path_str = unsafe { read_cstr(path, "path") }?;
        let mode = parse_verify_mode(verify_mode)?;
        let index = RmatchIndex::open(Path::new(path_str), mode).map_err(|e| e.to_string())?;
        Ok(RmatchIndexHandle { index })
    }));
    match res {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_open");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_open_bytes(
    data: *const u8,
    len: usize,
    verify_mode: u32,
) -> *mut RmatchIndexHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<RmatchIndexHandle, String> {
        let mode = parse_verify_mode(verify_mode)?;
        let slice = if len == 0 {
            &[]
        } else {
            if data.is_null() {
                return Err("null RMATCH01 buffer with non-zero length".to_string());
            }
            if len > isize::MAX as usize {
                return Err("RMATCH01 buffer length exceeds isize::MAX".to_string());
            }
            // SAFETY: `data` is non-null and `0 < len <= isize::MAX`; caller guarantees `data` is valid for `len` bytes.
            unsafe { std::slice::from_raw_parts(data, len) }
        };
        if slice.is_empty() {
            return Err("empty RMATCH01 buffer".to_string());
        }
        let index = RmatchIndex::open_shared(Arc::from(slice), mode).map_err(|e| e.to_string())?;
        Ok(RmatchIndexHandle { index })
    }));
    match res {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_open_bytes");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_close(handle: *mut RmatchIndexHandle) {
    if !handle.is_null() {
        // SAFETY: `handle` was allocated by `Box::into_raw` in `rmatch_index_open*`.
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_record_count(handle: *const RmatchIndexHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: caller passes a valid non-null handle.
    unsafe { (*handle).index.record_count() as u32 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_cluster_count(handle: *const RmatchIndexHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: caller passes a valid non-null handle.
    unsafe { (*handle).index.cluster_count() as u32 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_stats_json(handle: *const RmatchIndexHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        let idx = unsafe { &(*handle).index };
        let obj = serde_json::json!({
            "provenance": idx.provenance,
            "model_name": idx.model.name,
            "columns": idx.column_names,
            "sources": idx.source_names,
            "cluster_summary": idx.metadata.cluster_summary,
        });
        serde_json::to_string(&obj).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_stats_json");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_warm(handle: *const RmatchIndexHandle) {
    if !handle.is_null() {
        // SAFETY: caller passes a valid non-null handle.
        unsafe { (*handle).index.warm() };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_warm_hybrid(handle: *const RmatchIndexHandle) {
    if !handle.is_null() {
        // SAFETY: caller passes a valid non-null handle.
        unsafe { (*handle).index.warm_hybrid() };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_grouped_json(
    handle: *const RmatchIndexHandle,
    query_json: *const c_char,
    top_k: u32,
    min_prob: f64,
    group_by_cluster: u32,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        if !min_prob.is_finite() {
            return Err("min_prob must be finite".to_string());
        }
        let raw = unsafe { read_cstr(query_json, "query_json") }?;
        let query = parse_record_json_map(raw).map_err(|e| format!("invalid query_json: {e}"))?;
        let idx = unsafe { &(*handle).index };
        let resp = idx.match_record_grouped(
            &query,
            top_k.min(10_000) as usize,
            min_prob.clamp(0.0, 1.0),
            group_by_cluster != 0,
        );
        serde_json::to_string(&resp).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_match_grouped_json");
            ptr::null_mut()
        }
    }
}

/// Pure-integer-register ABI variant of [`rmatch_index_match_grouped_json`] taking IEEE-754 `f64::to_bits()`
/// in `min_prob_bits` for lossless float passing through integer-only FFI loaders (e.g. Go `syscall.LazyDLL`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_grouped_bits_json(
    handle: *const RmatchIndexHandle,
    query_json: *const c_char,
    top_k: u32,
    min_prob_bits: u64,
    group_by_cluster: u32,
) -> *mut c_char {
    let min_prob = f64::from_bits(min_prob_bits);
    unsafe { rmatch_index_match_grouped_json(handle, query_json, top_k, min_prob, group_by_cluster) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_json(
    handle: *const RmatchIndexHandle,
    query_json: *const c_char,
    top_k: u32,
    min_prob: f64,
) -> *mut c_char {
    unsafe { rmatch_index_match_grouped_json(handle, query_json, top_k, min_prob, 0) }
}

/// Integer-only ABI variant of [`rmatch_index_match_json`] where `min_prob_ppm` is in `[0..=1_000_000]`
/// (parts-per-million, e.g. `500_000` == `0.50`). Retained for backwards compatibility.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_ppm_json(
    handle: *const RmatchIndexHandle,
    query_json: *const c_char,
    top_k: u32,
    min_prob_ppm: u32,
) -> *mut c_char {
    let min_prob = (f64::from(min_prob_ppm.min(1_000_000))) / 1_000_000.0;
    unsafe { rmatch_index_match_grouped_json(handle, query_json, top_k, min_prob, 0) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_batch_json(
    handle: *const RmatchIndexHandle,
    queries_json: *const c_char,
    top_k: u32,
    min_prob: f64,
    group_by_cluster: u32,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        if !min_prob.is_finite() {
            return Err("min_prob must be finite".to_string());
        }
        let raw = unsafe { read_cstr(queries_json, "queries_json") }?;
        let vals: Vec<serde_json::Value> =
            serde_json::from_str(raw).map_err(|e| format!("invalid queries_json array: {e}"))?;
        let mut queries = Vec::with_capacity(vals.len());
        for (i, v) in vals.into_iter().enumerate() {
            let map = json_value_to_record_map(&v).map_err(|e| format!("invalid query[{i}]: {e}"))?;
            queries.push(map);
        }
        let idx = unsafe { &(*handle).index };
        let k = top_k.min(10_000) as usize;
        let mp = min_prob.clamp(0.0, 1.0);
        let grouped = group_by_cluster != 0;

        let responses: Vec<MatchResponse> = if queries.len() < 16 {
            queries.iter().map(|q| idx.match_record_grouped(q, k, mp, grouped)).collect()
        } else {
            let threads =
                std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get).min(queries.len());
            let chunk_size = queries.len().div_ceil(threads);
            let mut chunks: Vec<Vec<MatchResponse>> = vec![Vec::new(); threads];
            std::thread::scope(|s| {
                for (ti, slot) in chunks.iter_mut().enumerate() {
                    let start = ti * chunk_size;
                    if start >= queries.len() {
                        continue;
                    }
                    let end = (start + chunk_size).min(queries.len());
                    let slice = &queries[start..end];
                    s.spawn(move || {
                        *slot = slice.iter().map(|q| idx.match_record_grouped(q, k, mp, grouped)).collect();
                    });
                }
            });
            chunks.into_iter().flatten().collect()
        };
        serde_json::to_string(&responses).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_match_batch_json");
            ptr::null_mut()
        }
    }
}

/// Pure-integer-register ABI variant of [`rmatch_index_match_batch_json`] taking IEEE-754 `f64::to_bits()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_batch_bits_json(
    handle: *const RmatchIndexHandle,
    queries_json: *const c_char,
    top_k: u32,
    min_prob_bits: u64,
    group_by_cluster: u32,
) -> *mut c_char {
    let min_prob = f64::from_bits(min_prob_bits);
    unsafe { rmatch_index_match_batch_json(handle, queries_json, top_k, min_prob, group_by_cluster) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_top_clusters_json(
    handle: *const RmatchIndexHandle,
    limit: u32,
    min_size: u32,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        let idx = unsafe { &(*handle).index };
        let clusters = idx.top_clusters((limit.min(10_000)) as usize, (min_size.max(1)) as usize);
        serde_json::to_string(&clusters).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_top_clusters_json");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_explain_records_json(
    handle: *const RmatchIndexHandle,
    left_json: *const c_char,
    right_json: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        let ra = unsafe { read_cstr(left_json, "record_a_json") }?;
        let rb = unsafe { read_cstr(right_json, "record_b_json") }?;
        let ma = parse_record_json_map(ra).map_err(|e| format!("invalid record_a_json: {e}"))?;
        let mb = parse_record_json_map(rb).map_err(|e| format!("invalid record_b_json: {e}"))?;
        let idx = unsafe { &(*handle).index };
        let tf_refs = idx.tf_col_refs();
        let expl = explain_record_maps_tf(&idx.model, &tf_refs, "record_a", &ma, "record_b", &mb);
        serde_json::to_string(&expl).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_explain_records_json");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_explain_ids_json(
    handle: *const RmatchIndexHandle,
    left_key: *const c_char,
    right_key: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        let l = unsafe { read_cstr(left_key, "left_key") }?;
        let r = unsafe { read_cstr(right_key, "right_key") }?;
        let idx = unsafe { &(*handle).index };
        let lid = idx.resolve_key(l).ok_or_else(|| format!("left_key '{l}' not found"))?;
        let rid = idx.resolve_key(r).ok_or_else(|| format!("right_key '{r}' not found"))?;
        let expl = idx.explain_ids(lid, rid).ok_or("record id out of range")?;
        serde_json::to_string(&expl).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_explain_ids_json");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_get_entity_json(
    handle: *const RmatchIndexHandle,
    key_or_id: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        let k = unsafe { read_cstr(key_or_id, "key_or_id") }?;
        let idx = unsafe { &(*handle).index };
        let rid = idx.resolve_key(k).ok_or_else(|| format!("entity '{k}' not found"))?;
        let view = idx.get_entity(rid).ok_or("entity out of range")?;
        serde_json::to_string(&view).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_get_entity_json");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_get_cluster_json(
    handle: *const RmatchIndexHandle,
    cluster_id: u32,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null index handle".to_string());
        }
        let idx = unsafe { &(*handle).index };
        let view = idx.get_cluster(ClusterId(cluster_id)).ok_or_else(|| format!("cluster {cluster_id} not found"))?;
        serde_json::to_string(&view).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_index_get_cluster_json");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_normalize_text(mode: *const c_char, input: *const c_char) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let mode_str = unsafe { read_cstr(mode, "mode") }?;
        let inp = unsafe { read_cstr(input, "input") }?;
        let m = match mode_str.trim().to_ascii_lowercase().as_str() {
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
            other => return Err(format!("unknown normalize mode '{other}'")),
        };
        Ok(normalize_value(inp, m))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_normalize_text");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_validate_iin_bin(input: *const c_char) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let inp = unsafe { read_cstr(input, "input") }?;
        let obj = match validate_iin_bin(inp) {
            Some(info) => serde_json::json!({ "valid": true, "info": info }),
            None => serde_json::json!({ "valid": false, "info": null }),
        };
        serde_json::to_string(&obj).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(&s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside rmatch_validate_iin_bin");
            ptr::null_mut()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmatch_core::model::ModelSpec;
    use rmatch_core::pipeline::{RunOptions, generate_synthetic_kz_dataset, run_resolution};

    #[test]
    fn ffi_open_bytes_match_and_normalize() {
        assert_eq!(rmatch_abi_version(), RMATCH_ABI_VERSION);
        let (table, _) = generate_synthetic_kz_dataset(20, 99);
        let model = ModelSpec::default_person_kz();
        let res = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        let idx = RmatchIndex::build("ffi_test", &table, &model, &res.clusters, res.blocking_stats);
        let bytes = idx.to_bytes().unwrap();

        unsafe {
            let h = rmatch_index_open_bytes(bytes.as_ptr(), bytes.len(), 1);
            assert!(!h.is_null());
            assert_eq!(rmatch_index_record_count(h), 20);
            assert!(rmatch_index_cluster_count(h) <= 20);

            let q = serde_json::to_string(&table.row_map(rmatch_core::storage::RecordId(0))).unwrap();
            let cq = CString::new(q.as_str()).unwrap();
            let out = rmatch_index_match_json(h, cq.as_ptr(), 5, 0.5);
            assert!(!out.is_null());
            let out_str = CStr::from_ptr(out).to_str().unwrap();
            assert!(out_str.contains("\"hits\""));
            rmatch_free_string(out);

            rmatch_index_warm_hybrid(h);
            rmatch_index_warm(h);

            let out_ppm = rmatch_index_match_ppm_json(h, cq.as_ptr(), 5, 1_000_000);
            assert!(!out_ppm.is_null());
            let out_ppm_str = CStr::from_ptr(out_ppm).to_str().unwrap();
            assert!(out_ppm_str.contains("\"hits\":[]"), "ppm=1_000_000 should filter out prob < 1.0: {out_ppm_str}");
            rmatch_free_string(out_ppm);

            // top_k == 0 returns 0 hits
            let out_zero = rmatch_index_match_grouped_bits_json(h, cq.as_ptr(), 0, 0.0_f64.to_bits(), 1);
            assert!(!out_zero.is_null());
            assert!(CStr::from_ptr(out_zero).to_str().unwrap().contains("\"hits\":[]"));
            rmatch_free_string(out_zero);

            // Exact IEEE-754 bits variant + grouped matching + batch + top_clusters + explain_records
            let out_grp = rmatch_index_match_grouped_bits_json(h, cq.as_ptr(), 5, 0.5_f64.to_bits(), 1);
            assert!(!out_grp.is_null());
            assert!(CStr::from_ptr(out_grp).to_str().unwrap().contains("\"hits\""));
            rmatch_free_string(out_grp);

            let q_batch = CString::new(format!("[{q},{q}]")).unwrap();
            let out_batch = rmatch_index_match_batch_bits_json(h, q_batch.as_ptr(), 5, 0.5_f64.to_bits(), 1);
            assert!(!out_batch.is_null());
            let batch_vals: Vec<serde_json::Value> =
                serde_json::from_str(CStr::from_ptr(out_batch).to_str().unwrap()).unwrap();
            assert_eq!(batch_vals.len(), 2);
            rmatch_free_string(out_batch);

            let out_top = rmatch_index_top_clusters_json(h, 5, 1);
            assert!(!out_top.is_null());
            let top_vals: Vec<serde_json::Value> =
                serde_json::from_str(CStr::from_ptr(out_top).to_str().unwrap()).unwrap();
            assert!(!top_vals.is_empty());
            rmatch_free_string(out_top);

            let out_expl = rmatch_index_explain_records_json(h, cq.as_ptr(), cq.as_ptr());
            assert!(!out_expl.is_null());
            assert!(CStr::from_ptr(out_expl).to_str().unwrap().contains("\"decision\":\"match\""));
            rmatch_free_string(out_expl);

            let mode = CString::new("opf_strip").unwrap();
            let inp = CString::new("ТОО \"Астана-Строй\"").unwrap();
            let norm = rmatch_normalize_text(mode.as_ptr(), inp.as_ptr());
            assert_eq!(CStr::from_ptr(norm).to_str().unwrap(), "astana stroi");
            rmatch_free_string(norm);

            rmatch_index_close(h);
        }
    }

    #[test]
    fn ffi_open_bytes_rejects_null_empty_and_oversized_len_safely() {
        unsafe {
            // (null, 0) must not dereference null and must return null + error message
            let h0 = rmatch_index_open_bytes(ptr::null(), 0, 1);
            assert!(h0.is_null());
            let err0 = CStr::from_ptr(rmatch_last_error()).to_str().unwrap();
            assert!(err0.contains("empty"), "unexpected error: {err0}");

            // (null, 1) must fail cleanly without UB
            let h1 = rmatch_index_open_bytes(ptr::null(), 1, 1);
            assert!(h1.is_null());
            let err1 = CStr::from_ptr(rmatch_last_error()).to_str().unwrap();
            assert!(err1.contains("null"), "unexpected error: {err1}");

            // (non-null, isize::MAX + 1) must fail cleanly without calling slice::from_raw_parts
            let byte = 0u8;
            let h2 = rmatch_index_open_bytes(&raw const byte, (isize::MAX as usize) + 1, 1);
            assert!(h2.is_null());
            let err2 = CStr::from_ptr(rmatch_last_error()).to_str().unwrap();
            assert!(err2.contains("isize::MAX"), "unexpected error: {err2}");
        }
    }
}
