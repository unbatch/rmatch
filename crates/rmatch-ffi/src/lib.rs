//! Flat C-ABI (`cdylib`) over `rmatch-core` for C, C++, Go (`syscall.LazyDLL` / `cgo`), and other FFI callers.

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
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| c"unknown error".to_owned());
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

/// Convert a nullable NUL-terminated UTF-8 C string pointer to `&str`.
///
/// # Safety
/// If `p` is non-null, it must point to a valid NUL-terminated C string that remains immutable
/// for the lifetime `'a`.
unsafe fn read_cstr<'a>(p: *const c_char, label: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("null pointer for {label}"));
    }
    // SAFETY: `p` is non-null and the caller guarantees a valid NUL-terminated C string alive for `'a`.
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

/// Borrow the [`RmatchIndex`] behind an opaque handle after checking for NULL and alignment.
///
/// # Safety
/// If `handle` is non-null and properly aligned, it must point to a valid, live
/// [`RmatchIndexHandle`] for lifetime `'a`.
unsafe fn handle_index_ref<'a>(handle: *const RmatchIndexHandle) -> Result<&'a RmatchIndex, String> {
    if handle.is_null() {
        return Err("null index handle".to_string());
    }
    if !handle.is_aligned() {
        let align = std::mem::align_of::<RmatchIndexHandle>();
        return Err(format!("misaligned index handle (required alignment: {align} bytes)"));
    }
    // SAFETY: `handle` is non-null, properly aligned, and caller guarantees it points to a live `RmatchIndexHandle` for `'a`.
    Ok(unsafe { &(*handle).index })
}

/// Opaque FFI handle owning a zero-copy [`RmatchIndex`].
#[derive(Debug)]
pub struct RmatchIndexHandle {
    index: RmatchIndex,
}

/// Return the `rmatch-ffi` C-ABI version (`RMATCH_ABI_VERSION`).
#[unsafe(no_mangle)]
pub extern "C" fn rmatch_abi_version() -> u32 {
    RMATCH_ABI_VERSION
}

/// Return a pointer to the last thread-local error message, or NULL if none.
#[unsafe(no_mangle)]
pub extern "C" fn rmatch_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
        Some(cs) => cs.as_ptr(),
        None => ptr::null(),
    })
}

/// Free a heap-allocated C string previously returned by this library.
///
/// # Safety
/// `ptr` must either be NULL or a pointer previously returned by an `rmatch_*` function and not
/// already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_free_string(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            // SAFETY: `ptr` is non-null and caller guarantees it came from `CString::into_raw` in this library.
            unsafe {
                let _ = CString::from_raw(ptr);
            }
        }
    }));
}

/// Open an `RMATCH01` binary index file from disk via zero-copy `mmap`.
///
/// # Safety
/// If `path` is non-null, it must point to a valid NUL-terminated UTF-8 C string for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_open(path: *const c_char, verify_mode: u32) -> *mut RmatchIndexHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<RmatchIndexHandle, String> {
        // SAFETY: caller guarantees `path` is NULL or a valid NUL-terminated C string for this call.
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

/// Open an `RMATCH01` binary index from an in-memory byte buffer.
///
/// # Safety
/// When `len > 0`, `data` must point to at least `len` initialized, readable bytes for the duration of the call.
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

/// Close and free an [`RmatchIndexHandle`] previously created by `rmatch_index_open*`.
///
/// # Safety
/// `handle` must either be NULL or a live pointer returned by `rmatch_index_open` / `rmatch_index_open_bytes`
/// that has no concurrent readers and has not already been closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_close(handle: *mut RmatchIndexHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() && handle.is_aligned() {
            // SAFETY: `handle` is non-null, aligned, and caller guarantees exclusive ownership from `Box::into_raw`.
            unsafe {
                let _ = Box::from_raw(handle);
            }
        }
    }));
}

/// Return the number of records in the index, or `0` if `handle` is NULL or misaligned.
///
/// # Safety
/// `handle` must either be NULL or point to a valid, live [`RmatchIndexHandle`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_record_count(handle: *const RmatchIndexHandle) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || !handle.is_aligned() {
            return 0;
        }
        // SAFETY: `handle` is non-null, aligned, and caller guarantees it points to a live `RmatchIndexHandle`.
        unsafe { (*handle).index.provenance.record_count }
    }))
    .unwrap_or(0)
}

/// Return the number of resolved clusters in the index, or `0` if `handle` is NULL or misaligned.
///
/// # Safety
/// `handle` must either be NULL or point to a valid, live [`RmatchIndexHandle`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_cluster_count(handle: *const RmatchIndexHandle) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || !handle.is_aligned() {
            return 0;
        }
        // SAFETY: `handle` is non-null, aligned, and caller guarantees it points to a live `RmatchIndexHandle`.
        unsafe { (*handle).index.provenance.cluster_count }
    }))
    .unwrap_or(0)
}

/// Serialize index provenance, schema, and cluster summary as a newly allocated JSON C string.
///
/// # Safety
/// `handle` must either be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_stats_json(handle: *const RmatchIndexHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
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

/// Prefault all hot index arrays into RAM.
///
/// # Safety
/// `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_warm(handle: *const RmatchIndexHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() && handle.is_aligned() {
            // SAFETY: `handle` is non-null, aligned, and caller guarantees it points to a live `RmatchIndexHandle`.
            unsafe { (*handle).index.warm() };
        }
    }));
}

/// Advise random access on cold blobs and prefault hot fence/TF headers.
///
/// # Safety
/// `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_warm_hybrid(handle: *const RmatchIndexHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() && handle.is_aligned() {
            // SAFETY: `handle` is non-null, aligned, and caller guarantees it points to a live `RmatchIndexHandle`.
            unsafe { (*handle).index.warm_hybrid() };
        }
    }));
}

/// Match a JSON query record against the index (optionally grouping hits by cluster) and return a
/// newly allocated JSON C string.
///
/// # Safety
/// - `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
/// - `query_json` must be NULL or point to a valid NUL-terminated UTF-8 C string for the duration of the call.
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
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
        if !min_prob.is_finite() {
            return Err("min_prob must be finite".to_string());
        }
        // SAFETY: caller guarantees `query_json` is NULL or a valid NUL-terminated C string for this call.
        let raw = unsafe { read_cstr(query_json, "query_json") }?;
        let query = parse_record_json_map(raw).map_err(|e| format!("invalid query_json: {e}"))?;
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
///
/// # Safety
/// Same safety preconditions as [`rmatch_index_match_grouped_json`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_grouped_bits_json(
    handle: *const RmatchIndexHandle,
    query_json: *const c_char,
    top_k: u32,
    min_prob_bits: u64,
    group_by_cluster: u32,
) -> *mut c_char {
    let min_prob = f64::from_bits(min_prob_bits);
    // SAFETY: caller upholds the identical pointer preconditions of `rmatch_index_match_grouped_json`.
    unsafe { rmatch_index_match_grouped_json(handle, query_json, top_k, min_prob, group_by_cluster) }
}

/// Match a JSON query record against the index and return a newly allocated JSON C string.
///
/// # Safety
/// Same safety preconditions as [`rmatch_index_match_grouped_json`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_json(
    handle: *const RmatchIndexHandle,
    query_json: *const c_char,
    top_k: u32,
    min_prob: f64,
) -> *mut c_char {
    // SAFETY: caller upholds the identical pointer preconditions of `rmatch_index_match_grouped_json`.
    unsafe { rmatch_index_match_grouped_json(handle, query_json, top_k, min_prob, 0) }
}

/// Integer-only ABI variant of [`rmatch_index_match_json`] where `min_prob_ppm` is in `[0..=1_000_000]`
/// (parts-per-million, e.g. `500_000` == `0.50`). Retained for backwards compatibility.
///
/// # Safety
/// Same safety preconditions as [`rmatch_index_match_json`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_ppm_json(
    handle: *const RmatchIndexHandle,
    query_json: *const c_char,
    top_k: u32,
    min_prob_ppm: u32,
) -> *mut c_char {
    let min_prob = (f64::from(min_prob_ppm.min(1_000_000))) / 1_000_000.0;
    // SAFETY: caller upholds the identical pointer preconditions of `rmatch_index_match_grouped_json`.
    unsafe { rmatch_index_match_grouped_json(handle, query_json, top_k, min_prob, 0) }
}

/// Match a JSON array of query records in parallel and return a newly allocated JSON array string.
///
/// # Safety
/// - `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
/// - `queries_json` must be NULL or point to a valid NUL-terminated UTF-8 C string for the duration of the call.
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
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
        if !min_prob.is_finite() {
            return Err("min_prob must be finite".to_string());
        }
        // SAFETY: caller guarantees `queries_json` is NULL or a valid NUL-terminated C string for this call.
        let raw = unsafe { read_cstr(queries_json, "queries_json") }?;
        let vals: Vec<serde_json::Value> =
            serde_json::from_str(raw).map_err(|e| format!("invalid queries_json array: {e}"))?;
        let mut queries = Vec::with_capacity(vals.len());
        for (i, v) in vals.into_iter().enumerate() {
            let map = json_value_to_record_map(&v).map_err(|e| format!("invalid query[{i}]: {e}"))?;
            queries.push(map);
        }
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
///
/// # Safety
/// Same safety preconditions as [`rmatch_index_match_batch_json`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_match_batch_bits_json(
    handle: *const RmatchIndexHandle,
    queries_json: *const c_char,
    top_k: u32,
    min_prob_bits: u64,
    group_by_cluster: u32,
) -> *mut c_char {
    let min_prob = f64::from_bits(min_prob_bits);
    // SAFETY: caller upholds the identical pointer preconditions of `rmatch_index_match_batch_json`.
    unsafe { rmatch_index_match_batch_json(handle, queries_json, top_k, min_prob, group_by_cluster) }
}

/// Return the largest resolved clusters as a newly allocated JSON array string.
///
/// # Safety
/// `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_top_clusters_json(
    handle: *const RmatchIndexHandle,
    limit: u32,
    min_size: u32,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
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

/// Explain two inline JSON records using the index's model and TF table.
///
/// # Safety
/// - `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
/// - `left_json` and `right_json` must be NULL or point to valid NUL-terminated UTF-8 C strings for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_explain_records_json(
    handle: *const RmatchIndexHandle,
    left_json: *const c_char,
    right_json: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
        // SAFETY: caller guarantees `left_json` is NULL or a valid NUL-terminated C string for this call.
        let ra = unsafe { read_cstr(left_json, "record_a_json") }?;
        // SAFETY: caller guarantees `right_json` is NULL or a valid NUL-terminated C string for this call.
        let rb = unsafe { read_cstr(right_json, "record_b_json") }?;
        let ma = parse_record_json_map(ra).map_err(|e| format!("invalid record_a_json: {e}"))?;
        let mb = parse_record_json_map(rb).map_err(|e| format!("invalid record_b_json: {e}"))?;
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

/// Explain the pairwise Fellegi-Sunter Waterfall score between two indexed records as JSON.
///
/// # Safety
/// - `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
/// - `left_key` and `right_key` must be NULL or point to valid NUL-terminated UTF-8 C strings for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_explain_ids_json(
    handle: *const RmatchIndexHandle,
    left_key: *const c_char,
    right_key: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
        // SAFETY: caller guarantees `left_key` is NULL or a valid NUL-terminated C string for this call.
        let l = unsafe { read_cstr(left_key, "left_key") }?;
        // SAFETY: caller guarantees `right_key` is NULL or a valid NUL-terminated C string for this call.
        let r = unsafe { read_cstr(right_key, "right_key") }?;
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

/// Fetch one indexed entity record and its cluster membership as JSON.
///
/// # Safety
/// - `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
/// - `key_or_id` must be NULL or point to a valid NUL-terminated UTF-8 C string for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_get_entity_json(
    handle: *const RmatchIndexHandle,
    key_or_id: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
        // SAFETY: caller guarantees `key_or_id` is NULL or a valid NUL-terminated C string for this call.
        let k = unsafe { read_cstr(key_or_id, "key_or_id") }?;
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

/// Fetch a resolved entity cluster and all its member records as JSON.
///
/// # Safety
/// `handle` must be NULL or point to a valid, live [`RmatchIndexHandle`] for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_index_get_cluster_json(
    handle: *const RmatchIndexHandle,
    cluster_id: u32,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees non-null aligned `handle` points to a live `RmatchIndexHandle` for this call.
        let idx = unsafe { handle_index_ref(handle) }?;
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

/// Normalize UTF-8 text using a named `rmatch` normalizer mode.
///
/// # Safety
/// `mode` and `input` must each be NULL or point to valid NUL-terminated UTF-8 C strings for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_normalize_text(mode: *const c_char, input: *const c_char) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees `mode` is NULL or a valid NUL-terminated C string for this call.
        let mode_str = unsafe { read_cstr(mode, "mode") }?;
        // SAFETY: caller guarantees `input` is NULL or a valid NUL-terminated C string for this call.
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
            "digits" => NormalizeMode::Digits,
            "arabic_lat" => NormalizeMode::ArabicLat,
            "greek_lat" => NormalizeMode::GreekLat,
            "cjk_lat" => NormalizeMode::CjkLat,
            "unicode_translit" => NormalizeMode::UnicodeTranslit,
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

/// Validate a Kazakhstan 12-digit IIN/BIN and return parsed metadata as JSON.
///
/// # Safety
/// `input` must be NULL or point to a valid NUL-terminated UTF-8 C string for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rmatch_validate_iin_bin(input: *const c_char) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        // SAFETY: caller guarantees `input` is NULL or a valid NUL-terminated C string for this call.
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

        // SAFETY: `bytes` is a live slice for the duration of `rmatch_index_open_bytes`.
        let h = unsafe { rmatch_index_open_bytes(bytes.as_ptr(), bytes.len(), 1) };
        assert!(!h.is_null());
        // SAFETY: `h` is a live handle returned by `rmatch_index_open_bytes`.
        assert_eq!(unsafe { rmatch_index_record_count(h) }, 20);
        // SAFETY: `h` is a live handle returned by `rmatch_index_open_bytes`.
        assert!(unsafe { rmatch_index_cluster_count(h) } <= 20);

        let q = serde_json::to_string(&table.row_map(rmatch_core::storage::RecordId(0))).unwrap();
        let cq = CString::new(q.as_str()).unwrap();
        // SAFETY: `h` is live and `cq` is a valid NUL-terminated UTF-8 CString.
        let out = unsafe { rmatch_index_match_json(h, cq.as_ptr(), 5, 0.5) };
        assert!(!out.is_null());
        // SAFETY: `out` is non-null and returned by `rmatch_index_match_json`.
        let out_str = unsafe { CStr::from_ptr(out) }.to_str().unwrap();
        assert!(out_str.contains("\"hits\""));
        // SAFETY: `out` was allocated by `rmatch_index_match_json` and is freed once.
        unsafe { rmatch_free_string(out) };

        // SAFETY: `h` is a live handle returned by `rmatch_index_open_bytes`.
        unsafe { rmatch_index_warm_hybrid(h) };
        // SAFETY: `h` is a live handle returned by `rmatch_index_open_bytes`.
        unsafe { rmatch_index_warm(h) };

        // SAFETY: `h` is live and `cq` is a valid NUL-terminated UTF-8 CString.
        let out_ppm = unsafe { rmatch_index_match_ppm_json(h, cq.as_ptr(), 5, 1_000_000) };
        assert!(!out_ppm.is_null());
        // SAFETY: `out_ppm` is non-null and returned by `rmatch_index_match_ppm_json`.
        let out_ppm_str = unsafe { CStr::from_ptr(out_ppm) }.to_str().unwrap();
        assert!(out_ppm_str.contains("\"hits\":[]"), "ppm=1_000_000 should filter out prob < 1.0: {out_ppm_str}");
        // SAFETY: `out_ppm` was allocated by `rmatch_index_match_ppm_json` and is freed once.
        unsafe { rmatch_free_string(out_ppm) };

        // top_k == 0 returns 0 hits
        // SAFETY: `h` is live and `cq` is a valid NUL-terminated UTF-8 CString.
        let out_zero = unsafe { rmatch_index_match_grouped_bits_json(h, cq.as_ptr(), 0, 0.0_f64.to_bits(), 1) };
        assert!(!out_zero.is_null());
        // SAFETY: `out_zero` is non-null and returned by `rmatch_index_match_grouped_bits_json`.
        assert!(unsafe { CStr::from_ptr(out_zero) }.to_str().unwrap().contains("\"hits\":[]"));
        // SAFETY: `out_zero` was allocated by `rmatch_index_match_grouped_bits_json` and is freed once.
        unsafe { rmatch_free_string(out_zero) };

        // Exact IEEE-754 bits variant + grouped matching + batch + top_clusters + explain_records
        // SAFETY: `h` is live and `cq` is a valid NUL-terminated UTF-8 CString.
        let out_grp = unsafe { rmatch_index_match_grouped_bits_json(h, cq.as_ptr(), 5, 0.5_f64.to_bits(), 1) };
        assert!(!out_grp.is_null());
        // SAFETY: `out_grp` is non-null and returned by `rmatch_index_match_grouped_bits_json`.
        assert!(unsafe { CStr::from_ptr(out_grp) }.to_str().unwrap().contains("\"hits\""));
        // SAFETY: `out_grp` was allocated by `rmatch_index_match_grouped_bits_json` and is freed once.
        unsafe { rmatch_free_string(out_grp) };

        let q_batch = CString::new(format!("[{q},{q}]")).unwrap();
        // SAFETY: `h` is live and `q_batch` is a valid NUL-terminated UTF-8 CString.
        let out_batch = unsafe { rmatch_index_match_batch_bits_json(h, q_batch.as_ptr(), 5, 0.5_f64.to_bits(), 1) };
        assert!(!out_batch.is_null());
        // SAFETY: `out_batch` is non-null and returned by `rmatch_index_match_batch_bits_json`.
        let batch_vals: Vec<serde_json::Value> =
            serde_json::from_str(unsafe { CStr::from_ptr(out_batch) }.to_str().unwrap()).unwrap();
        assert_eq!(batch_vals.len(), 2);
        // SAFETY: `out_batch` was allocated by `rmatch_index_match_batch_bits_json` and is freed once.
        unsafe { rmatch_free_string(out_batch) };

        // SAFETY: `h` is a live handle returned by `rmatch_index_open_bytes`.
        let out_top = unsafe { rmatch_index_top_clusters_json(h, 5, 1) };
        assert!(!out_top.is_null());
        // SAFETY: `out_top` is non-null and returned by `rmatch_index_top_clusters_json`.
        let top_vals: Vec<serde_json::Value> =
            serde_json::from_str(unsafe { CStr::from_ptr(out_top) }.to_str().unwrap()).unwrap();
        assert_ne!(top_vals.len(), 0);
        // SAFETY: `out_top` was allocated by `rmatch_index_top_clusters_json` and is freed once.
        unsafe { rmatch_free_string(out_top) };

        // SAFETY: `h` is live and `cq` is a valid NUL-terminated UTF-8 CString.
        let out_expl = unsafe { rmatch_index_explain_records_json(h, cq.as_ptr(), cq.as_ptr()) };
        assert!(!out_expl.is_null());
        // SAFETY: `out_expl` is non-null and returned by `rmatch_index_explain_records_json`.
        assert!(unsafe { CStr::from_ptr(out_expl) }.to_str().unwrap().contains("\"decision\":\"match\""));
        // SAFETY: `out_expl` was allocated by `rmatch_index_explain_records_json` and is freed once.
        unsafe { rmatch_free_string(out_expl) };

        let mode = CString::new("opf_strip").unwrap();
        let inp = CString::new("ТОО \"Астана-Строй\"").unwrap();
        // SAFETY: `mode` and `inp` are valid NUL-terminated UTF-8 CStrings.
        let norm = unsafe { rmatch_normalize_text(mode.as_ptr(), inp.as_ptr()) };
        // SAFETY: `norm` is non-null and returned by `rmatch_normalize_text`.
        assert_eq!(unsafe { CStr::from_ptr(norm) }.to_str().unwrap(), "astana stroi");
        // SAFETY: `norm` was allocated by `rmatch_normalize_text` and is freed once.
        unsafe { rmatch_free_string(norm) };

        // Exercise remaining C-ABI exports (stats, entity, cluster, explain, validate_iin_bin)
        // SAFETY: `h` is a live handle returned by `rmatch_index_open_bytes`.
        let stats = unsafe { rmatch_index_stats_json(h) };
        assert!(!stats.is_null());
        // SAFETY: `stats` is non-null and returned by `rmatch_index_stats_json`.
        assert!(unsafe { CStr::from_ptr(stats) }.to_str().unwrap().contains("\"provenance\""));
        // SAFETY: `stats` was allocated by `rmatch_index_stats_json` and is freed once.
        unsafe { rmatch_free_string(stats) };

        let k0 = CString::new("0").unwrap();
        let k1 = CString::new("1").unwrap();
        // SAFETY: `h` is live and `k0` is a valid NUL-terminated UTF-8 CString.
        let ent = unsafe { rmatch_index_get_entity_json(h, k0.as_ptr()) };
        assert!(!ent.is_null());
        // SAFETY: `ent` is non-null and returned by `rmatch_index_get_entity_json`.
        assert!(unsafe { CStr::from_ptr(ent) }.to_str().unwrap().contains("\"record_id\":0"));
        // SAFETY: `ent` was allocated by `rmatch_index_get_entity_json` and is freed once.
        unsafe { rmatch_free_string(ent) };

        // SAFETY: `h` is a live handle returned by `rmatch_index_open_bytes`.
        let cl = unsafe { rmatch_index_get_cluster_json(h, 0) };
        assert!(!cl.is_null());
        // SAFETY: `cl` is non-null and returned by `rmatch_index_get_cluster_json`.
        assert!(unsafe { CStr::from_ptr(cl) }.to_str().unwrap().contains("\"cluster_id\":0"));
        // SAFETY: `cl` was allocated by `rmatch_index_get_cluster_json` and is freed once.
        unsafe { rmatch_free_string(cl) };

        // SAFETY: `h` is live and `k0`/`k1` are valid NUL-terminated UTF-8 CStrings.
        let expl = unsafe { rmatch_index_explain_ids_json(h, k0.as_ptr(), k1.as_ptr()) };
        assert!(!expl.is_null());
        // SAFETY: `expl` is non-null and returned by `rmatch_index_explain_ids_json`.
        assert!(unsafe { CStr::from_ptr(expl) }.to_str().unwrap().contains("\"match_weight\""));
        // SAFETY: `expl` was allocated by `rmatch_index_explain_ids_json` and is freed once.
        unsafe { rmatch_free_string(expl) };

        let bad_iin = CString::new("000000000000").unwrap();
        // SAFETY: `bad_iin` is a valid NUL-terminated UTF-8 CString.
        let iin_out = unsafe { rmatch_validate_iin_bin(bad_iin.as_ptr()) };
        assert!(!iin_out.is_null());
        // SAFETY: `iin_out` is non-null and returned by `rmatch_validate_iin_bin`.
        assert!(unsafe { CStr::from_ptr(iin_out) }.to_str().unwrap().contains("\"valid\":false"));
        // SAFETY: `iin_out` was allocated by `rmatch_validate_iin_bin` and is freed once.
        unsafe { rmatch_free_string(iin_out) };

        // SAFETY: `h` is live, has no active readers, and is closed once.
        unsafe { rmatch_index_close(h) };
    }

    #[test]
    fn ffi_open_bytes_rejects_null_empty_and_oversized_len_safely() {
        // SAFETY: NULL handle is explicitly permitted for count accessors.
        assert_eq!(unsafe { rmatch_index_record_count(ptr::null()) }, 0);
        // SAFETY: NULL handle is explicitly permitted for count accessors.
        assert_eq!(unsafe { rmatch_index_cluster_count(ptr::null()) }, 0);

        // SAFETY: NULL with len=0 is explicitly permitted by `rmatch_index_open_bytes`.
        let h0 = unsafe { rmatch_index_open_bytes(ptr::null(), 0, 1) };
        assert!(h0.is_null());
        // SAFETY: `rmatch_last_error()` returns a valid thread-local NUL-terminated C string after an error.
        let err0 = unsafe { CStr::from_ptr(rmatch_last_error()) }.to_str().unwrap();
        assert!(err0.contains("empty"), "unexpected error: {err0}");

        // SAFETY: `rmatch_index_open_bytes` checks for NULL before forming a slice.
        let h1 = unsafe { rmatch_index_open_bytes(ptr::null(), 1, 1) };
        assert!(h1.is_null());
        // SAFETY: `rmatch_last_error()` returns a valid thread-local NUL-terminated C string after an error.
        let err1 = unsafe { CStr::from_ptr(rmatch_last_error()) }.to_str().unwrap();
        assert!(err1.contains("null"), "unexpected error: {err1}");

        let byte = 0u8;
        // SAFETY: `rmatch_index_open_bytes` rejects `len > isize::MAX` before forming a slice.
        let h2 = unsafe { rmatch_index_open_bytes(&raw const byte, (isize::MAX as usize) + 1, 1) };
        assert!(h2.is_null());
        // SAFETY: `rmatch_last_error()` returns a valid thread-local NUL-terminated C string after an error.
        let err2 = unsafe { CStr::from_ptr(rmatch_last_error()) }.to_str().unwrap();
        assert!(err2.contains("isize::MAX"), "unexpected error: {err2}");

        // NULL handle/string free/close must be safe no-ops
        // SAFETY: NULL is explicitly permitted for `rmatch_free_string` and `rmatch_index_close`.
        unsafe { rmatch_free_string(ptr::null_mut()) };
        // SAFETY: NULL is explicitly permitted for `rmatch_index_close`.
        unsafe { rmatch_index_close(ptr::null_mut()) };
    }

    #[test]
    fn ffi_rejects_null_and_misaligned_handles_safely() {
        type CheckFn = fn(*const RmatchIndexHandle, &CStr, &CStr, &CStr) -> *mut c_char;

        assert!(std::mem::align_of::<RmatchIndexHandle>() > 1);
        let misaligned = ptr::without_provenance::<RmatchIndexHandle>(1);
        let misaligned_mut = ptr::without_provenance_mut::<RmatchIndexHandle>(1);
        assert!(!misaligned.is_aligned());

        // SAFETY: `rmatch_index_*` checks NULL and `is_aligned()` before dereferencing `handle`.
        unsafe { rmatch_index_warm(ptr::null()) };
        // SAFETY: `rmatch_index_*` checks NULL and `is_aligned()` before dereferencing `handle`.
        unsafe { rmatch_index_warm_hybrid(ptr::null()) };
        // SAFETY: `rmatch_index_*` checks `is_aligned()` before dereferencing `handle`.
        assert_eq!(unsafe { rmatch_index_record_count(misaligned) }, 0);
        // SAFETY: `rmatch_index_*` checks `is_aligned()` before dereferencing `handle`.
        assert_eq!(unsafe { rmatch_index_cluster_count(misaligned) }, 0);
        // SAFETY: `rmatch_index_*` checks `is_aligned()` before dereferencing `handle`.
        unsafe { rmatch_index_warm(misaligned) };
        // SAFETY: `rmatch_index_*` checks `is_aligned()` before dereferencing `handle`.
        unsafe { rmatch_index_warm_hybrid(misaligned) };
        // SAFETY: `rmatch_index_close` checks `is_aligned()` before calling `Box::from_raw`.
        unsafe { rmatch_index_close(misaligned_mut) };

        let q = CString::new("{}").unwrap();
        let batch = CString::new("[{}]").unwrap();
        let key = CString::new("0").unwrap();

        let checks: [(&str, CheckFn); 12] = [
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("stats", |h, _, _, _| unsafe { rmatch_index_stats_json(h) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("match_grouped", |h, q, _, _| unsafe { rmatch_index_match_grouped_json(h, q.as_ptr(), 5, 0.5, 0) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("match_grouped_bits", |h, q, _, _| unsafe {
                rmatch_index_match_grouped_bits_json(h, q.as_ptr(), 5, 0.5_f64.to_bits(), 1)
            }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("match", |h, q, _, _| unsafe { rmatch_index_match_json(h, q.as_ptr(), 5, 0.5) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("match_ppm", |h, q, _, _| unsafe { rmatch_index_match_ppm_json(h, q.as_ptr(), 5, 500_000) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("match_batch", |h, _, b, _| unsafe { rmatch_index_match_batch_json(h, b.as_ptr(), 5, 0.5, 0) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("match_batch_bits", |h, _, b, _| unsafe {
                rmatch_index_match_batch_bits_json(h, b.as_ptr(), 5, 0.5_f64.to_bits(), 1)
            }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("top_clusters", |h, _, _, _| unsafe { rmatch_index_top_clusters_json(h, 5, 1) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("explain_records", |h, q, _, _| unsafe { rmatch_index_explain_records_json(h, q.as_ptr(), q.as_ptr()) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("explain_ids", |h, _, _, k| unsafe { rmatch_index_explain_ids_json(h, k.as_ptr(), k.as_ptr()) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("get_entity", |h, _, _, k| unsafe { rmatch_index_get_entity_json(h, k.as_ptr()) }),
            // SAFETY: all functions validate NULL and `handle.is_aligned()` before dereferencing.
            ("get_cluster", |h, _, _, _| unsafe { rmatch_index_get_cluster_json(h, 0) }),
        ];

        for (label, call) in checks {
            let null_out = call(ptr::null(), &q, &batch, &key);
            assert!(null_out.is_null(), "{label} must reject null handle");
            // SAFETY: each failing call records a valid thread-local NUL-terminated error message.
            let null_err = unsafe { CStr::from_ptr(rmatch_last_error()) }.to_str().unwrap();
            assert!(null_err.contains("null"), "{label} unexpected null error: {null_err}");

            let mis_out = call(misaligned, &q, &batch, &key);
            assert!(mis_out.is_null(), "{label} must reject misaligned handle");
            // SAFETY: each failing call records a valid thread-local NUL-terminated error message.
            let mis_err = unsafe { CStr::from_ptr(rmatch_last_error()) }.to_str().unwrap();
            assert!(mis_err.contains("misaligned"), "{label} unexpected misaligned error: {mis_err}");
        }
    }
}
