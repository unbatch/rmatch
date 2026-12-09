#![no_main]

use std::ffi::CString;

use libfuzzer_sys::fuzz_target;
use rmatch_ffi::{
    rmatch_free_string, rmatch_index_close, rmatch_index_cluster_count, rmatch_index_explain_ids_json,
    rmatch_index_get_cluster_json, rmatch_index_get_entity_json, rmatch_index_match_json, rmatch_index_match_ppm_json,
    rmatch_index_open_bytes, rmatch_index_record_count, rmatch_index_stats_json, rmatch_normalize_text,
    rmatch_validate_iin_bin,
};

const NORMALIZE_MODES: [&str; 14] = [
    "none",
    "lower_trim",
    "ascii_fold",
    "kz_ru_lat",
    "phonetic",
    "opf_strip",
    "name_tokens",
    "phone",
    "date",
    "iin_bin",
    "email",
    "id_alnum",
    "alias_kz_ru_lat",
    "invalid_mode",
];

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let verify_mode = u32::from(data[0] % 4);
    let mode_idx = usize::from(data.get(1).copied().unwrap_or(0)) % NORMALIZE_MODES.len();
    let payload = &data[1..];
    let sanitized: Vec<u8> = payload.iter().copied().filter(|&b| b != 0).take(512).collect();
    let query_cstr = CString::new(sanitized.iter().copied().take(256).collect::<Vec<u8>>())
        .unwrap_or_else(|_| CString::new("{}").unwrap());

    // 1. Fuzz C-ABI RMATCH01 buffer decoder (including invalid verify_mode == 3)
    unsafe {
        let handle = rmatch_index_open_bytes(payload.as_ptr(), payload.len(), verify_mode);
        if !handle.is_null() {
            // `verify_mode == 2` (`HeaderOnly`) intentionally skips internal offset/index bounds checks
            // for trusted snapshots, so close immediately after `open_bytes`.
            if verify_mode != 2 {
                let _ = rmatch_index_record_count(handle);
                let _ = rmatch_index_cluster_count(handle);
                let stats = rmatch_index_stats_json(handle);
                rmatch_free_string(stats);

                let m1 = rmatch_index_match_json(handle, query_cstr.as_ptr(), 5, 0.5);
                rmatch_free_string(m1);
                let m2 = rmatch_index_match_ppm_json(handle, query_cstr.as_ptr(), 5, 500_000);
                rmatch_free_string(m2);

                let k0 = CString::new("0").unwrap();
                let k1 = CString::new("1").unwrap();
                let ent = rmatch_index_get_entity_json(handle, k0.as_ptr());
                rmatch_free_string(ent);
                let cl = rmatch_index_get_cluster_json(handle, 0);
                rmatch_free_string(cl);
                let expl = rmatch_index_explain_ids_json(handle, k0.as_ptr(), k1.as_ptr());
                rmatch_free_string(expl);
            }
            rmatch_index_close(handle);
        }
    }

    // 2. Fuzz standalone C-ABI text normalizer & IIN/BIN validator across all modes
    if let Ok(c_inp) = CString::new(sanitized) {
        let mode = CString::new(NORMALIZE_MODES[mode_idx]).unwrap();
        unsafe {
            let norm = rmatch_normalize_text(mode.as_ptr(), c_inp.as_ptr());
            rmatch_free_string(norm);
            let iin = rmatch_validate_iin_bin(c_inp.as_ptr());
            rmatch_free_string(iin);
        }
    }
});
