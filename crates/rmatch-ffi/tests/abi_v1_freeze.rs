//! C-ABI v1 freeze guard verifying every one of the 24 exported `rmatch_*` symbols in
//! `crates/rmatch-ffi/include/rmatch.h` and their Rust `extern "C"` signatures remain intact.

use std::collections::BTreeMap;
use std::ffi::c_char;

use rmatch_ffi::{RMATCH_ABI_VERSION, RmatchIndexHandle, rmatch_abi_version};

const HEADER: &str = include_str!("../include/rmatch.h");

/// Strip `/* ... */` and `// ...` comments from a C header without losing line structure.
fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

/// Normalize whitespace and pointer spacing in a single C function declaration.
fn normalize_c_decl(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .replace(" (", "(")
        .replace("( ", "(")
        .replace(" )", ")")
        .replace(" ,", ",")
        .replace("* ", "*")
        .trim()
        .to_string()
}

/// Parse all `rmatch_*` function prototypes from `include/rmatch.h` into `symbol -> normalized_decl`.
fn parse_header_prototypes(header: &str) -> BTreeMap<String, String> {
    let stripped = strip_c_comments(header);
    let mut code = String::with_capacity(stripped.len());
    for line in stripped.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed == "extern \"C\" {"
            || trimmed == "}"
            || trimmed.starts_with("typedef ")
        {
            continue;
        }
        code.push_str(trimmed);
        code.push(' ');
    }

    let mut protos = BTreeMap::new();
    for stmt in code.split(';') {
        let s = stmt.trim();
        if s.is_empty() || s.starts_with("typedef ") || s.contains('{') || s.contains('}') {
            continue;
        }
        let Some(open_paren) = s.find('(') else {
            continue;
        };
        let prefix = s[..open_paren].trim();
        let sym_start = prefix.rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).map_or(0, |idx| idx + 1);
        let sym = &prefix[sym_start..];
        if !sym.starts_with("rmatch_") {
            continue;
        }
        let norm = normalize_c_decl(s);
        let prev = protos.insert(sym.to_string(), norm);
        assert!(prev.is_none(), "duplicate C-ABI declaration for symbol {sym}");
    }
    protos
}

#[test]
fn header_contains_exact_24_frozen_v1_symbols_and_signatures() {
    assert_eq!(RMATCH_ABI_VERSION, 1);
    assert_eq!(rmatch_abi_version(), 1);
    assert!(HEADER.contains("#define RMATCH_ABI_VERSION 1u"));
    assert!(HEADER.contains("#define RMATCH_VERIFY_STRUCTURAL 0u"));
    assert!(HEADER.contains("#define RMATCH_VERIFY_FULL 1u"));
    assert!(HEADER.contains("#define RMATCH_VERIFY_HEADER_ONLY 2u"));

    let expected: &[(&str, &str)] = &[
        // ABI & Error Handling (3)
        ("rmatch_abi_version", "uint32_t rmatch_abi_version(void)"),
        ("rmatch_last_error", "const char *rmatch_last_error(void)"),
        ("rmatch_free_string", "void rmatch_free_string(char *ptr)"),
        // Index Lifecycle (3)
        ("rmatch_index_open", "RmatchIndexHandle *rmatch_index_open(const char *path, uint32_t verify_mode)"),
        (
            "rmatch_index_open_bytes",
            "RmatchIndexHandle *rmatch_index_open_bytes(const uint8_t *data, size_t len, uint32_t verify_mode)",
        ),
        ("rmatch_index_close", "void rmatch_index_close(RmatchIndexHandle *handle)"),
        // Metadata & Warmup (5)
        ("rmatch_index_record_count", "uint32_t rmatch_index_record_count(const RmatchIndexHandle *handle)"),
        ("rmatch_index_cluster_count", "uint32_t rmatch_index_cluster_count(const RmatchIndexHandle *handle)"),
        ("rmatch_index_stats_json", "char *rmatch_index_stats_json(const RmatchIndexHandle *handle)"),
        ("rmatch_index_warm", "void rmatch_index_warm(const RmatchIndexHandle *handle)"),
        ("rmatch_index_warm_hybrid", "void rmatch_index_warm_hybrid(const RmatchIndexHandle *handle)"),
        // Matching, Explainability & Inspection (11)
        (
            "rmatch_index_match_json",
            "char *rmatch_index_match_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, double min_prob)",
        ),
        (
            "rmatch_index_match_ppm_json",
            "char *rmatch_index_match_ppm_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, uint32_t min_prob_ppm)",
        ),
        (
            "rmatch_index_match_grouped_json",
            "char *rmatch_index_match_grouped_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, double min_prob, uint32_t group_by_cluster)",
        ),
        (
            "rmatch_index_match_grouped_bits_json",
            "char *rmatch_index_match_grouped_bits_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, uint64_t min_prob_bits, uint32_t group_by_cluster)",
        ),
        (
            "rmatch_index_match_batch_json",
            "char *rmatch_index_match_batch_json(const RmatchIndexHandle *handle, const char *queries_json, uint32_t top_k, double min_prob, uint32_t group_by_cluster)",
        ),
        (
            "rmatch_index_match_batch_bits_json",
            "char *rmatch_index_match_batch_bits_json(const RmatchIndexHandle *handle, const char *queries_json, uint32_t top_k, uint64_t min_prob_bits, uint32_t group_by_cluster)",
        ),
        (
            "rmatch_index_top_clusters_json",
            "char *rmatch_index_top_clusters_json(const RmatchIndexHandle *handle, uint32_t limit, uint32_t min_size)",
        ),
        (
            "rmatch_index_explain_ids_json",
            "char *rmatch_index_explain_ids_json(const RmatchIndexHandle *handle, const char *left_key, const char *right_key)",
        ),
        (
            "rmatch_index_explain_records_json",
            "char *rmatch_index_explain_records_json(const RmatchIndexHandle *handle, const char *record_a_json, const char *record_b_json)",
        ),
        (
            "rmatch_index_get_entity_json",
            "char *rmatch_index_get_entity_json(const RmatchIndexHandle *handle, const char *key_or_id)",
        ),
        (
            "rmatch_index_get_cluster_json",
            "char *rmatch_index_get_cluster_json(const RmatchIndexHandle *handle, uint32_t cluster_id)",
        ),
        // Standalone Normalization & Validation (2)
        ("rmatch_normalize_text", "char *rmatch_normalize_text(const char *mode, const char *input)"),
        ("rmatch_validate_iin_bin", "char *rmatch_validate_iin_bin(const char *input)"),
    ];

    assert_eq!(expected.len(), 24);
    let parsed = parse_header_prototypes(HEADER);
    assert_eq!(
        parsed.len(),
        24,
        "expected exactly 24 frozen C-ABI v1 symbols in include/rmatch.h, found {}",
        parsed.len()
    );

    for &(sym, expected_sig) in expected {
        let actual = parsed.get(sym).unwrap_or_else(|| panic!("missing frozen C-ABI v1 symbol '{sym}' in rmatch.h"));
        assert_eq!(actual, expected_sig, "C-ABI v1 signature drift detected for '{sym}'");
    }
}

#[test]
fn rust_ffi_exports_match_all_24_v1_signatures_at_compile_time() {
    // Compile-time verification (zero unsafe!) that every Rust `extern "C"` export matches the
    // frozen v1 C-ABI signature exactly. Any accidental change fails to compile.
    let _: extern "C" fn() -> u32 = rmatch_ffi::rmatch_abi_version;
    let _: extern "C" fn() -> *const c_char = rmatch_ffi::rmatch_last_error;
    let _: unsafe extern "C" fn(*mut c_char) = rmatch_ffi::rmatch_free_string;

    let _: unsafe extern "C" fn(*const c_char, u32) -> *mut RmatchIndexHandle = rmatch_ffi::rmatch_index_open;
    let _: unsafe extern "C" fn(*const u8, usize, u32) -> *mut RmatchIndexHandle = rmatch_ffi::rmatch_index_open_bytes;
    let _: unsafe extern "C" fn(*mut RmatchIndexHandle) = rmatch_ffi::rmatch_index_close;

    let _: unsafe extern "C" fn(*const RmatchIndexHandle) -> u32 = rmatch_ffi::rmatch_index_record_count;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle) -> u32 = rmatch_ffi::rmatch_index_cluster_count;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle) -> *mut c_char = rmatch_ffi::rmatch_index_stats_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle) = rmatch_ffi::rmatch_index_warm;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle) = rmatch_ffi::rmatch_index_warm_hybrid;

    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, u32, f64) -> *mut c_char =
        rmatch_ffi::rmatch_index_match_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, u32, u32) -> *mut c_char =
        rmatch_ffi::rmatch_index_match_ppm_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, u32, f64, u32) -> *mut c_char =
        rmatch_ffi::rmatch_index_match_grouped_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, u32, u64, u32) -> *mut c_char =
        rmatch_ffi::rmatch_index_match_grouped_bits_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, u32, f64, u32) -> *mut c_char =
        rmatch_ffi::rmatch_index_match_batch_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, u32, u64, u32) -> *mut c_char =
        rmatch_ffi::rmatch_index_match_batch_bits_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, u32, u32) -> *mut c_char =
        rmatch_ffi::rmatch_index_top_clusters_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, *const c_char) -> *mut c_char =
        rmatch_ffi::rmatch_index_explain_ids_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char, *const c_char) -> *mut c_char =
        rmatch_ffi::rmatch_index_explain_records_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, *const c_char) -> *mut c_char =
        rmatch_ffi::rmatch_index_get_entity_json;
    let _: unsafe extern "C" fn(*const RmatchIndexHandle, u32) -> *mut c_char =
        rmatch_ffi::rmatch_index_get_cluster_json;

    let _: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_char = rmatch_ffi::rmatch_normalize_text;
    let _: unsafe extern "C" fn(*const c_char) -> *mut c_char = rmatch_ffi::rmatch_validate_iin_bin;
}
