#![no_main]

use libfuzzer_sys::fuzz_target;
use rmatch_core::normalize::{NormalizeMode, normalize_value, validate_iin_bin};
use rmatch_core::similarity::{
    alias_best_match, cosine_trigrams, damerau_levenshtein_sim, date_abs_diff_days, geo_haversine_km, jaccard_tokens,
    jaro, jaro_winkler, minhash_signature, monge_elkan, numeric_abs_diff, relative_numeric_diff,
};

const ALL_MODES: [NormalizeMode; 13] = [
    NormalizeMode::None,
    NormalizeMode::LowerTrim,
    NormalizeMode::AsciiFold,
    NormalizeMode::KzRuLat,
    NormalizeMode::Phonetic,
    NormalizeMode::OpfStrip,
    NormalizeMode::NameTokens,
    NormalizeMode::Phone,
    NormalizeMode::Date,
    NormalizeMode::IinBin,
    NormalizeMode::Email,
    NormalizeMode::IdAlnum,
    NormalizeMode::AliasKzRuLat,
];

fuzz_target!(|data: &[u8]| {
    // Keep worst-case edit-distance inputs bounded so fuzz throughput stays high.
    let bounded = &data[..data.len().min(1024)];
    let text = String::from_utf8_lossy(bounded);
    let mid = text.floor_char_boundary(text.len() / 2);
    let (a, b) = text.split_at(mid);

    for mode in ALL_MODES {
        let _ = normalize_value(a, mode);
    }
    let _ = validate_iin_bin(a);

    let _ = jaro(a, b);
    let _ = jaro_winkler(a, b);
    let _ = damerau_levenshtein_sim(a, b);
    let _ = jaccard_tokens(a, b);
    let _ = cosine_trigrams(a, b);
    let _ = monge_elkan(a, b);
    let _ = alias_best_match(a, b, "|");
    let _ = numeric_abs_diff(a, b);
    let _ = relative_numeric_diff(a, b);
    let _ = date_abs_diff_days(a, b);
    let _ = geo_haversine_km(a, b);
    let _ = minhash_signature(a, 16, 3);
});
