//! Pure-Rust, zero-dependency regional and financial identifier validators with canonical
//! normalization support (`KzIinBin`, `RuInn`, `RuOgrn`, `UaEdrpou`, `UaRnokpp`, `EuVat`, `Lei`,
//! `Iban`, `Bic`).

use serde::{Deserialize, Serialize};

use crate::normalize::validate_iin_bin;

/// Supported regional, tax, corporate, and financial identifier standards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidatedIdKind {
    /// Kazakhstan 12-digit Individual Identification Number (IIN) or Business Identification Number (BIN).
    KzIinBin,
    /// Russian Federation 10-digit (legal entity) or 12-digit (individual) Taxpayer Identification Number (INN).
    RuInn,
    /// Russian Federation 13-digit OGRN (legal entity) or 15-digit OGRNIP (individual entrepreneur).
    RuOgrn,
    /// Ukrainian 8-digit Unified State Register of Enterprises and Organizations code (EDRPOU).
    UaEdrpou,
    /// Ukrainian 10-digit Individual Taxpayer Registration Number (RNOKPP / IPN).
    UaRnokpp,
    /// European Union Value Added Tax identification number across all 27 member states.
    EuVat,
    /// ISO 17442 20-character Legal Entity Identifier (LEI).
    Lei,
    /// ISO 13616 International Bank Account Number (IBAN).
    Iban,
    /// ISO 9362 Business Identifier Code (SWIFT/BIC).
    Bic,
}

impl ValidatedIdKind {
    /// Return `true` if `raw` is a valid identifier of this kind.
    #[must_use]
    pub fn validate(self, raw: &str) -> bool {
        validate_id(self, raw)
    }

    /// Normalize and validate `raw`, returning its canonical uppercase/digit representation if valid.
    #[must_use]
    pub fn normalize_and_validate(self, raw: &str) -> Option<String> {
        normalize_and_validate_id(self, raw)
    }
}

/// Validate `raw` against the specified [`ValidatedIdKind`].
#[must_use]
pub fn validate_id(kind: ValidatedIdKind, raw: &str) -> bool {
    normalize_and_validate_id(kind, raw).is_some()
}

/// Normalize `raw` (stripping allowed separators and uppercasing where applicable) and validate
/// its format and official check digit(s).
///
/// Returns `Some(canonical)` on success and `None` for invalid, malformed, or dummy (all-zero)
/// identifiers.
///
/// # Canonicalization notes
/// - Digit-only IDs (`KzIinBin`, `RuInn`, `RuOgrn`, `UaEdrpou`, `UaRnokpp`): ASCII spaces and
///   hyphens are stripped; any other non-digit character is rejected.
/// - `EuVat`: ASCII spaces, hyphens, and dots are stripped and ASCII letters are uppercased.
/// - `Lei`, `Iban`: ASCII spaces and hyphens are stripped and ASCII letters are uppercased.
/// - `Bic`: ASCII spaces and hyphens are stripped, ASCII letters are uppercased, and an 11-char
///   primary-office BIC ending in `"XXX"` is canonicalized to its equivalent 8-char BIC (e.g.,
///   `"HSBKKZKXXXX"` -> `"HSBKKZKX"`). Non-`"XXX"` 11-char branch codes are preserved as 11 chars.
#[must_use]
pub fn normalize_and_validate_id(kind: ValidatedIdKind, raw: &str) -> Option<String> {
    match kind {
        ValidatedIdKind::KzIinBin => normalize_validate_kz_iin_bin(raw),
        ValidatedIdKind::RuInn => normalize_validate_ru_inn(raw),
        ValidatedIdKind::RuOgrn => normalize_validate_ru_ogrn(raw),
        ValidatedIdKind::UaEdrpou => normalize_validate_ua_edrpou(raw),
        ValidatedIdKind::UaRnokpp => normalize_validate_ua_rnokpp(raw),
        ValidatedIdKind::EuVat => normalize_validate_eu_vat(raw),
        ValidatedIdKind::Lei => normalize_validate_lei(raw),
        ValidatedIdKind::Iban => normalize_validate_iban(raw),
        ValidatedIdKind::Bic => normalize_validate_bic(raw),
    }
}

fn extract_strict_digits(raw: &str, max_len: usize) -> Option<String> {
    let mut out = String::with_capacity(max_len);
    for ch in raw.chars() {
        if ch.is_ascii_whitespace() || ch == '-' {
            continue;
        }
        if !ch.is_ascii_digit() || out.len() >= max_len {
            return None;
        }
        out.push(ch);
    }
    if out.is_empty() || out.bytes().all(|b| b == b'0') {
        return None;
    }
    Some(out)
}

fn extract_alnum_upper(raw: &str, strip_dots: bool, max_len: usize) -> Option<String> {
    let mut out = String::with_capacity(max_len);
    for ch in raw.chars() {
        if ch.is_ascii_whitespace() || ch == '-' || (strip_dots && ch == '.') {
            continue;
        }
        if !ch.is_ascii() || out.len() >= max_len {
            return None;
        }
        out.push(ch.to_ascii_uppercase());
    }
    if out.is_empty() {
        return None;
    }
    Some(out)
}

#[inline]
const fn digit_u32(b: u8) -> u32 {
    (b - b'0') as u32
}

#[inline]
const fn digit_i32(b: u8) -> i32 {
    (b - b'0') as i32
}

#[inline]
fn all_digits(bytes: &[u8]) -> bool {
    bytes.iter().all(u8::is_ascii_digit)
}

#[inline]
fn all_zeros(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == b'0')
}

/// Incremental ISO 7064 Mod 97-10 step over uppercase ASCII alphanumerics (`0-9` -> `0..9`, `A-Z` -> `10..35`).
fn mod97_feed(mut acc: u32, bytes: &[u8]) -> Option<u32> {
    for &b in bytes {
        if b.is_ascii_digit() {
            acc = (acc * 10 + u32::from(b - b'0')) % 97;
        } else if b.is_ascii_uppercase() {
            let v = u32::from(b - b'A') + 10;
            acc = (acc * 100 + v) % 97;
        } else {
            return None;
        }
    }
    Some(acc)
}

/// ISO 7064 Mod 11,10 check digit over ASCII digit slice (last digit is the check digit).
fn verify_iso7064_mod11_10(digits: &[u8]) -> bool {
    if digits.len() < 2 || !all_digits(digits) || all_zeros(digits) {
        return false;
    }
    let mut product = 10u32;
    for &b in &digits[..digits.len() - 1] {
        let mut sum = (digit_u32(b) + product) % 10;
        if sum == 0 {
            sum = 10;
        }
        product = (2 * sum) % 11;
    }
    let check = (11 - product) % 10;
    check == digit_u32(digits[digits.len() - 1])
}

fn normalize_validate_kz_iin_bin(raw: &str) -> Option<String> {
    let digits = extract_strict_digits(raw, 12)?;
    if digits.len() != 12 {
        return None;
    }
    validate_iin_bin(&digits).map(|info| info.normalized)
}

fn normalize_validate_ru_inn(raw: &str) -> Option<String> {
    const W10: [u32; 9] = [2, 4, 10, 3, 5, 9, 4, 6, 8];
    const W11: [u32; 10] = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8];
    const W12: [u32; 11] = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8];

    let digits = extract_strict_digits(raw, 12)?;
    let b = digits.as_bytes();
    match b.len() {
        10 => {
            let sum: u32 = b[..9].iter().zip(W10).map(|(&d, w)| digit_u32(d) * w).sum();
            let check = (sum % 11) % 10;
            (check == digit_u32(b[9])).then_some(digits)
        }
        12 => {
            let sum11: u32 = b[..10].iter().zip(W11).map(|(&d, w)| digit_u32(d) * w).sum();
            let check11 = (sum11 % 11) % 10;
            if check11 != digit_u32(b[10]) {
                return None;
            }
            let sum12: u32 = b[..11].iter().zip(W12).map(|(&d, w)| digit_u32(d) * w).sum();
            let check12 = (sum12 % 11) % 10;
            (check12 == digit_u32(b[11])).then_some(digits)
        }
        _ => None,
    }
}

fn normalize_validate_ru_ogrn(raw: &str) -> Option<String> {
    let digits = extract_strict_digits(raw, 15)?;
    let b = digits.as_bytes();
    match b.len() {
        13 => {
            // Official FNS OGRN leading digit for legal entities: 1 or 5.
            if !matches!(b[0], b'1' | b'5') {
                return None;
            }
            let prefix: u64 = digits[..12].parse().ok()?;
            let check = (prefix % 11) % 10;
            (check == u64::from(b[12] - b'0')).then_some(digits)
        }
        15 => {
            // Official FNS OGRNIP leading digit for individual entrepreneurs: 3.
            if b[0] != b'3' {
                return None;
            }
            let prefix: u64 = digits[..14].parse().ok()?;
            let check = (prefix % 13) % 10;
            (check == u64::from(b[14] - b'0')).then_some(digits)
        }
        _ => None,
    }
}

fn normalize_validate_ua_edrpou(raw: &str) -> Option<String> {
    let digits = extract_strict_digits(raw, 8)?;
    let b = digits.as_bytes();
    if b.len() != 8 {
        return None;
    }
    let val: u32 = digits.parse().ok()?;
    let (w1, w2): ([u32; 7], [u32; 7]) = if (30_000_000..=60_000_000).contains(&val) {
        ([7, 1, 2, 3, 4, 5, 6], [9, 3, 4, 5, 6, 7, 8])
    } else {
        ([1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8, 9])
    };
    let mut rem: u32 = b[..7].iter().zip(w1).map(|(&d, w)| digit_u32(d) * w).sum::<u32>() % 11;
    if rem >= 10 {
        rem = b[..7].iter().zip(w2).map(|(&d, w)| digit_u32(d) * w).sum::<u32>() % 11;
    }
    let check = rem % 10;
    (check == digit_u32(b[7])).then_some(digits)
}

fn normalize_validate_ua_rnokpp(raw: &str) -> Option<String> {
    const WEIGHTS: [i32; 9] = [-1, 5, 7, 9, 4, 6, 10, 5, 7];

    let digits = extract_strict_digits(raw, 10)?;
    let b = digits.as_bytes();
    if b.len() != 10 {
        return None;
    }
    let sum: i32 = b[..9].iter().zip(WEIGHTS).map(|(&d, w)| digit_i32(d) * w).sum();
    let check = sum.rem_euclid(11) % 10;
    (check == digit_i32(b[9])).then_some(digits)
}

fn normalize_validate_eu_vat(raw: &str) -> Option<String> {
    let canon = extract_alnum_upper(raw, true, 16)?;
    let bytes = canon.as_bytes();
    if bytes.len() < 4 || !bytes[0].is_ascii_uppercase() || !bytes[1].is_ascii_uppercase() {
        return None;
    }
    let cc = &canon[..2];
    let body = &bytes[2..];
    let ok = match cc {
        "AT" => validate_eu_vat_at(body),
        "BE" => validate_eu_vat_be(body),
        "BG" => (body.len() == 9 || body.len() == 10) && all_digits(body) && !all_zeros(body),
        "CY" => body.len() == 9 && all_digits(&body[..8]) && !all_zeros(&body[..8]) && body[8].is_ascii_uppercase(),
        "CZ" => (8..=10).contains(&body.len()) && all_digits(body) && !all_zeros(body),
        "DE" => body.len() == 9 && body[0] != b'0' && verify_iso7064_mod11_10(body),
        "DK" => validate_eu_vat_dk(body),
        "EE" | "EL" => body.len() == 9 && all_digits(body) && !all_zeros(body),
        "ES" => validate_eu_vat_es(body),
        "FI" => validate_eu_vat_fi(body),
        "FR" => validate_eu_vat_fr(body),
        "HR" => body.len() == 11 && verify_iso7064_mod11_10(body),
        "HU" | "LU" | "MT" => body.len() == 8 && all_digits(body) && !all_zeros(body),
        "IE" => validate_eu_vat_ie(body),
        "IT" => validate_eu_vat_it(body),
        "LT" => (body.len() == 9 || body.len() == 12) && all_digits(body) && !all_zeros(body),
        "LV" => body.len() == 11 && all_digits(body) && !all_zeros(body),
        "NL" => validate_eu_vat_nl(bytes),
        "PL" => validate_eu_vat_pl(body),
        "PT" => validate_eu_vat_pt(body),
        "RO" => (2..=10).contains(&body.len()) && all_digits(body) && body[0] != b'0',
        "SE" => validate_eu_vat_se(body),
        "SI" => body.len() == 8 && all_digits(body) && body[0] != b'0',
        "SK" => validate_eu_vat_sk(body),
        _ => false,
    };
    ok.then_some(canon)
}

fn validate_eu_vat_at(body: &[u8]) -> bool {
    // ATU + 8 digits; weights [1, 2, 1, 2, 1, 2, 1] with digit-sum + 4 mod 10.
    if body.len() != 9 || body[0] != b'U' || !all_digits(&body[1..]) || all_zeros(&body[1..]) {
        return false;
    }
    let d = &body[1..];
    let mut sum = 0u32;
    for (i, &b) in d[..7].iter().enumerate() {
        let mut prod = digit_u32(b) * if i % 2 == 1 { 2 } else { 1 };
        if prod >= 10 {
            prod = (prod / 10) + (prod % 10);
        }
        sum += prod;
    }
    let check = (10 - ((sum + 4) % 10)) % 10;
    check == digit_u32(d[7])
}

fn validate_eu_vat_be(body: &[u8]) -> bool {
    // 10 digits starting with 0 or 1; 97 - (first_8 % 97) == last_2.
    if body.len() != 10 || !all_digits(body) || all_zeros(body) || !matches!(body[0], b'0' | b'1') {
        return false;
    }
    let Some(first8) = std::str::from_utf8(&body[..8]).ok().and_then(|s| s.parse::<u64>().ok()) else {
        return false;
    };
    let Some(last2) = std::str::from_utf8(&body[8..]).ok().and_then(|s| s.parse::<u64>().ok()) else {
        return false;
    };
    97 - (first8 % 97) == last2
}

fn validate_eu_vat_dk(body: &[u8]) -> bool {
    const W: [u32; 8] = [2, 7, 6, 5, 4, 3, 2, 1];
    if body.len() != 8 || !all_digits(body) || body[0] == b'0' {
        return false;
    }
    let sum: u32 = body.iter().zip(W).map(|(&b, w)| digit_u32(b) * w).sum();
    sum.is_multiple_of(11)
}

fn validate_eu_vat_es(body: &[u8]) -> bool {
    const NIF_LETTERS: &[u8; 23] = b"TRWAGMYFPDXBNJZSQVHLCKE";
    const CIF_LETTERS: &[u8; 10] = b"JABCDEFGHI";

    if body.len() != 9 {
        return false;
    }
    let first = body[0];
    let last = body[8];

    // Individual NIF: 8 ASCII digits (not all zeros) + mod-23 control letter.
    if first.is_ascii_digit() {
        if !all_digits(&body[..8]) || all_zeros(&body[..8]) {
            return false;
        }
        let Some(num) = std::str::from_utf8(&body[..8]).ok().and_then(|s| s.parse::<usize>().ok()) else {
            return false;
        };
        return last == NIF_LETTERS[num % 23];
    }

    if !all_digits(&body[1..8]) {
        return false;
    }

    // Foreigner NIE: [XYZ] + 7 digits + mod-23 control letter (X=0, Y=1, Z=2).
    if matches!(first, b'X' | b'Y' | b'Z') {
        let prefix: usize = match first {
            b'X' => 0,
            b'Y' => 1,
            _ => 2,
        };
        let Some(tail) = std::str::from_utf8(&body[1..8]).ok().and_then(|s| s.parse::<usize>().ok()) else {
            return false;
        };
        let num = prefix * 10_000_000 + tail;
        if num == 0 {
            return false;
        }
        return last == NIF_LETTERS[num % 23];
    }

    // Legal entity CIF (A..W excl. I/O/T) and special personal NIF (K/L/M).
    if !matches!(
        first,
        b'A' | b'B'
            | b'C'
            | b'D'
            | b'E'
            | b'F'
            | b'G'
            | b'H'
            | b'J'
            | b'K'
            | b'L'
            | b'M'
            | b'N'
            | b'P'
            | b'Q'
            | b'R'
            | b'S'
            | b'U'
            | b'V'
            | b'W'
    ) || all_zeros(&body[1..8])
    {
        return false;
    }

    let d = &body[1..8];
    let even_sum = digit_u32(d[1]) + digit_u32(d[3]) + digit_u32(d[5]);
    let mut odd_sum = 0u32;
    for &idx in &[0usize, 2, 4, 6] {
        let doubled = digit_u32(d[idx]) * 2;
        odd_sum += (doubled / 10) + (doubled % 10);
    }
    let ctrl = ((10 - ((even_sum + odd_sum) % 10)) % 10) as usize;
    let ctrl_digit = b'0' + u8::try_from(ctrl).unwrap_or(0);
    let ctrl_letter = CIF_LETTERS[ctrl];

    let is_province_00 = d[0] == b'0' && d[1] == b'0';
    if is_province_00 || matches!(first, b'P' | b'Q' | b'R' | b'S' | b'W' | b'N' | b'K' | b'L' | b'M') {
        last == ctrl_letter
    } else if matches!(first, b'A' | b'B' | b'E' | b'H') {
        last == ctrl_digit
    } else {
        last == ctrl_digit || last == ctrl_letter
    }
}

fn validate_eu_vat_fi(body: &[u8]) -> bool {
    const W: [u32; 7] = [7, 9, 10, 5, 8, 4, 2];
    if body.len() != 8 || !all_digits(body) || all_zeros(body) {
        return false;
    }
    let rem: u32 = body[..7].iter().zip(W).map(|(&b, w)| digit_u32(b) * w).sum::<u32>() % 11;
    if rem == 1 {
        return false;
    }
    let check = if rem == 0 { 0 } else { 11 - rem };
    check == digit_u32(body[7])
}

fn validate_eu_vat_fr(body: &[u8]) -> bool {
    // 2 key chars ([0-9A-HJ-NP-Z], excluding I/O) + 9-digit SIREN.
    if body.len() != 11 || !all_digits(&body[2..]) || all_zeros(&body[2..]) {
        return false;
    }
    let valid_key_char = |c: u8| c.is_ascii_digit() || (c.is_ascii_uppercase() && c != b'I' && c != b'O');
    if !valid_key_char(body[0]) || !valid_key_char(body[1]) {
        return false;
    }
    if body[0].is_ascii_digit() && body[1].is_ascii_digit() {
        let Some(siren) = std::str::from_utf8(&body[2..]).ok().and_then(|s| s.parse::<u64>().ok()) else {
            return false;
        };
        let key = u64::from(body[0] - b'0') * 10 + u64::from(body[1] - b'0');
        let expected = (12 + 3 * (siren % 97)) % 97;
        return key == expected;
    }
    true
}

fn validate_eu_vat_ie(body: &[u8]) -> bool {
    match body.len() {
        8 => {
            // Old format: [0-9][A-Z+*][0-9]{5}[A-Z]
            let old = body[0].is_ascii_digit()
                && (body[1].is_ascii_uppercase() || body[1] == b'+' || body[1] == b'*')
                && all_digits(&body[2..7])
                && body[7].is_ascii_uppercase()
                && !(body[0] == b'0' && all_zeros(&body[2..7]));
            // New 8-char format: [0-9]{7}[A-Z]
            let new8 = all_digits(&body[..7]) && !all_zeros(&body[..7]) && body[7].is_ascii_uppercase();
            old || new8
        }
        9 => {
            // New 9-char format: [0-9]{7}[A-Z]{2}
            all_digits(&body[..7])
                && !all_zeros(&body[..7])
                && body[7].is_ascii_uppercase()
                && body[8].is_ascii_uppercase()
        }
        _ => false,
    }
}

fn validate_eu_vat_it(body: &[u8]) -> bool {
    // 11 digits; Luhn-10 check on digits 0..10 producing digit 10.
    if body.len() != 11 || !all_digits(body) || all_zeros(&body[..7]) {
        return false;
    }
    let mut sum = 0u32;
    for (i, &b) in body[..10].iter().enumerate() {
        let d = digit_u32(b);
        if i % 2 == 0 {
            sum += d;
        } else {
            let doubled = d * 2;
            sum += if doubled > 9 { doubled - 9 } else { doubled };
        }
    }
    let check = (10 - (sum % 10)) % 10;
    check == digit_u32(body[10])
}

fn validate_eu_vat_nl(full: &[u8]) -> bool {
    const W: [u32; 8] = [9, 8, 7, 6, 5, 4, 3, 2];
    // NL + 9 digits + 'B' + 2 digits (01..=99).
    // Supports both classic legal-entity 11-proef (mod-11) and post-2020 sole-proprietor
    // BTW-id (ISO 7064 Mod 97-10).
    if full.len() != 14 {
        return false;
    }
    let body = &full[2..];
    if !all_digits(&body[..9])
        || all_zeros(&body[..9])
        || body[9] != b'B'
        || !all_digits(&body[10..12])
        || (body[10] == b'0' && body[11] == b'0')
    {
        return false;
    }
    // Classic 11-proef over first 9 digits.
    let mod11_rem: u32 = body[..8].iter().zip(W).map(|(&b, w)| digit_u32(b) * w).sum::<u32>() % 11;
    if mod11_rem < 10 && mod11_rem == digit_u32(body[8]) {
        return true;
    }
    // Post-2020 Dutch sole-proprietor BTW-id: ISO 7064 Mod 97-10 over full "NL...".
    mod97_feed(0, full) == Some(1)
}

fn validate_eu_vat_pl(body: &[u8]) -> bool {
    const W: [u32; 9] = [6, 5, 7, 2, 3, 4, 5, 6, 7];
    if body.len() != 10 || !all_digits(body) || all_zeros(body) {
        return false;
    }
    let rem: u32 = body[..9].iter().zip(W).map(|(&b, w)| digit_u32(b) * w).sum::<u32>() % 11;
    rem < 10 && rem == digit_u32(body[9])
}

fn validate_eu_vat_pt(body: &[u8]) -> bool {
    const W: [u32; 8] = [9, 8, 7, 6, 5, 4, 3, 2];
    if body.len() != 9 || !all_digits(body) || body[0] == b'0' {
        return false;
    }
    let rem: u32 = body[..8].iter().zip(W).map(|(&b, w)| digit_u32(b) * w).sum::<u32>() % 11;
    let check = if rem < 2 { 0 } else { 11 - rem };
    check == digit_u32(body[8])
}

fn validate_eu_vat_se(body: &[u8]) -> bool {
    // 12 digits ending in "01"; Luhn-10 over digits 0..10.
    if body.len() != 12 || !all_digits(body) || all_zeros(&body[..10]) || body[10] != b'0' || body[11] != b'1' {
        return false;
    }
    let mut sum = 0u32;
    for (i, &b) in body[..9].iter().enumerate() {
        let d = digit_u32(b);
        if i % 2 == 0 {
            let doubled = d * 2;
            sum += if doubled > 9 { doubled - 9 } else { doubled };
        } else {
            sum += d;
        }
    }
    let check = (10 - (sum % 10)) % 10;
    check == digit_u32(body[9])
}

fn validate_eu_vat_sk(body: &[u8]) -> bool {
    if body.len() != 10 || !all_digits(body) || body[0] == b'0' {
        return false;
    }
    let Some(val) = std::str::from_utf8(body).ok().and_then(|s| s.parse::<u64>().ok()) else {
        return false;
    };
    val.is_multiple_of(11)
}

fn normalize_validate_lei(raw: &str) -> Option<String> {
    let canon = extract_alnum_upper(raw, false, 20)?;
    let b = canon.as_bytes();
    if b.len() != 20 {
        return None;
    }
    if !b[..18].iter().all(u8::is_ascii_alphanumeric) || !all_digits(&b[18..20]) {
        return None;
    }
    if all_zeros(&b[..18]) {
        return None;
    }
    // ISO 7064 Mod 97-10 check digits must be in 02..=98 (00, 01, 99 are forbidden).
    let check_digits = (b[18] - b'0') * 10 + (b[19] - b'0');
    if !(2..=98).contains(&check_digits) {
        return None;
    }
    (mod97_feed(0, b) == Some(1)).then_some(canon)
}

/// Official ISO 13616 SWIFT IBAN Registry lengths by ISO 3166-1 alpha-2 country code.
fn iban_country_length(cc: [u8; 2]) -> Option<usize> {
    let len = match &cc {
        b"NO" => 15,
        b"BE" => 16,
        b"DK" | b"FI" | b"FK" | b"FO" | b"GL" | b"NL" | b"SD" => 18,
        b"MK" | b"SI" => 19,
        b"AT" | b"BA" | b"EE" | b"KZ" | b"LT" | b"LU" | b"MN" | b"XK" => 20,
        b"CH" | b"HR" | b"LI" | b"LV" => 21,
        b"BG" | b"BH" | b"CR" | b"DE" | b"GB" | b"GE" | b"IE" | b"ME" | b"RS" | b"VA" => 22,
        b"AE" | b"GI" | b"IL" | b"IQ" | b"OM" | b"SO" | b"TL" => 23,
        b"AD" | b"CZ" | b"ES" | b"MD" | b"PK" | b"RO" | b"SA" | b"SE" | b"SK" | b"TN" | b"VG" => 24,
        b"LY" | b"PT" | b"ST" => 25,
        b"IS" | b"TR" => 26,
        b"BI" | b"DJ" | b"FR" | b"GR" | b"IT" | b"MC" | b"MR" | b"SM" => 27,
        b"AL" | b"AZ" | b"BY" | b"CY" | b"DO" | b"GT" | b"HN" | b"HU" | b"LB" | b"NI" | b"PL" | b"SV" => 28,
        b"BR" | b"EG" | b"PS" | b"QA" | b"UA" => 29,
        b"JO" | b"KW" | b"MU" | b"YE" => 30,
        b"MT" | b"SC" => 31,
        b"LC" => 32,
        b"RU" => 33,
        _ => return None,
    };
    Some(len)
}

fn normalize_validate_iban(raw: &str) -> Option<String> {
    let canon = extract_alnum_upper(raw, false, 34)?;
    let b = canon.as_bytes();
    if b.len() < 15 {
        return None;
    }
    if !b[0].is_ascii_uppercase() || !b[1].is_ascii_uppercase() {
        return None;
    }
    let expected_len = iban_country_length([b[0], b[1]])?;
    if b.len() != expected_len {
        return None;
    }
    if !b[2].is_ascii_digit() || !b[3].is_ascii_digit() {
        return None;
    }
    // ISO 7064 Mod 97-10 check digits must be in 02..=98 (00, 01, 99 are forbidden).
    let check_digits = (b[2] - b'0') * 10 + (b[3] - b'0');
    if !(2..=98).contains(&check_digits) {
        return None;
    }
    if !b[4..].iter().all(u8::is_ascii_alphanumeric) || all_zeros(&b[4..]) {
        return None;
    }
    let acc = mod97_feed(0, &b[4..])?;
    let acc = mod97_feed(acc, &b[..4])?;
    (acc == 1).then_some(canon)
}

fn normalize_validate_bic(raw: &str) -> Option<String> {
    let mut canon = extract_alnum_upper(raw, false, 11)?;
    let b = canon.as_bytes();
    if b.len() != 8 && b.len() != 11 {
        return None;
    }
    // [A-Z]{4}[A-Z]{2}[A-Z0-9]{2}([A-Z0-9]{3})?
    if !b[..6].iter().all(u8::is_ascii_uppercase) {
        return None;
    }
    if !b[6..].iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    if canon.len() == 11 && canon.ends_with("XXX") {
        canon.truncate(8);
    }
    Some(canon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::compute_iin_bin_check_digit;

    #[test]
    fn kz_iin_bin_validation() {
        let prefix = "90051430012";
        let cd = compute_iin_bin_check_digit(prefix).expect("valid prefix");
        let iin = format!("{prefix}{cd}");
        assert!(validate_id(ValidatedIdKind::KzIinBin, &iin));
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::KzIinBin, &format!(" 900514-30012{cd} ")), Some(iin));
        // Flip last digit -> invalid
        let bad_cd = (cd + 1) % 10;
        assert!(!validate_id(ValidatedIdKind::KzIinBin, &format!("{prefix}{bad_cd}")));
        // All zeros -> invalid
        assert!(!validate_id(ValidatedIdKind::KzIinBin, "000000000000"));
        // Embedded letters / UTF-8 -> invalid
        assert!(!validate_id(ValidatedIdKind::KzIinBin, &format!("A{prefix}{cd}")));
        assert!(!validate_id(ValidatedIdKind::KzIinBin, "90051430012ж"));
    }

    #[test]
    fn ru_inn_legal_and_individual() {
        // Real legal entity INNs (Sberbank, Gazprom, Yandex)
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::RuInn, "7707-083-893"), Some("7707083893".to_string()));
        assert!(validate_id(ValidatedIdKind::RuInn, "7736050003"));
        assert!(validate_id(ValidatedIdKind::RuInn, " 7736 207 543 "));
        // Wrong check digit
        assert!(!validate_id(ValidatedIdKind::RuInn, "7707083894"));

        // Official 12-digit individual INN test vector
        assert_eq!(
            normalize_and_validate_id(ValidatedIdKind::RuInn, "5001 0073 2259"),
            Some("500100732259".to_string())
        );
        // Wrong 11th or 12th digit
        assert!(!validate_id(ValidatedIdKind::RuInn, "500100732269"));
        assert!(!validate_id(ValidatedIdKind::RuInn, "500100732258"));

        // Dummies, wrong lengths, non-ASCII
        assert!(!validate_id(ValidatedIdKind::RuInn, "0000000000"));
        assert!(!validate_id(ValidatedIdKind::RuInn, "000000000000"));
        assert!(!validate_id(ValidatedIdKind::RuInn, "770708389"));
        assert!(!validate_id(ValidatedIdKind::RuInn, "77070838931"));
        assert!(!validate_id(ValidatedIdKind::RuInn, "ИНН7707083893"));
    }

    #[test]
    fn ru_ogrn_and_ogrnip() {
        // Real legal entity OGRNs (Sberbank, Gazprom)
        assert_eq!(
            normalize_and_validate_id(ValidatedIdKind::RuOgrn, "102-770-013-2195"),
            Some("1027700132195".to_string())
        );
        assert!(validate_id(ValidatedIdKind::RuOgrn, "1027700070518"));
        // Leading digit 5 legal entity OGRN: 508774600001 % 11 = 7 -> check digit 7
        let prefix5 = 508_774_600_001_u64;
        let cd5 = (prefix5 % 11) % 10;
        assert!(validate_id(ValidatedIdKind::RuOgrn, &format!("{prefix5}{cd5}")));
        // Wrong check digit / wrong leading digit
        assert!(!validate_id(ValidatedIdKind::RuOgrn, "1027700132196"));
        assert!(!validate_id(ValidatedIdKind::RuOgrn, "2027700132195"));

        // 15-digit OGRNIP (leading digit 3)
        let prefix_ip = 30_450_011_600_015_u64;
        let cd_ip = (prefix_ip % 13) % 10;
        let ogrnip = format!("{prefix_ip}{cd_ip}");
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::RuOgrn, &format!(" {ogrnip} ")), Some(ogrnip));
        assert!(!validate_id(ValidatedIdKind::RuOgrn, &format!("{prefix_ip}{}", (cd_ip + 1) % 10)));
        assert!(!validate_id(ValidatedIdKind::RuOgrn, "0000000000000"));
        assert!(!validate_id(ValidatedIdKind::RuOgrn, "000000000000000"));
    }

    #[test]
    fn ua_edrpou_dual_range_and_fallback() {
        // < 30_000_000 pass 1 (PrivatBank, Naftogaz)
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::UaEdrpou, " 1436-0570 "), Some("14360570".to_string()));
        assert!(validate_id(ValidatedIdKind::UaEdrpou, "20077720"));
        // < 30_000_000 fallback pass (Universal Bank: pass1 sum=87, 87%11=10 -> pass2 sum=123, 123%11=2)
        assert!(validate_id(ValidatedIdKind::UaEdrpou, "21133352"));
        // 30_000_000..=60_000_000 range (Nova Poshta)
        assert!(validate_id(ValidatedIdKind::UaEdrpou, "31316718"));
        // Invalid check digit, all zeros, bad length
        assert!(!validate_id(ValidatedIdKind::UaEdrpou, "14360571"));
        assert!(!validate_id(ValidatedIdKind::UaEdrpou, "31316719"));
        assert!(!validate_id(ValidatedIdKind::UaEdrpou, "00000000"));
        assert!(!validate_id(ValidatedIdKind::UaEdrpou, "1436057"));
    }

    #[test]
    fn ua_rnokpp_validation() {
        // Construct a valid 10-digit RNOKPP and also test negative-sum boundary.
        let weights = [-1_i32, 5, 7, 9, 4, 6, 10, 5, 7];
        let base = "318471069";
        let sum: i32 = base.bytes().zip(weights).map(|(b, w)| i32::from(b - b'0') * w).sum();
        let cd = sum.rem_euclid(11) % 10;
        let rnokpp = format!("{base}{cd}");
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::UaRnokpp, &format!("31847-1069{cd}")), Some(rnokpp));
        // Negative sum edge case: d[0]=9, rest 0 -> sum = -9, (-9).rem_euclid(11) = 2
        assert!(validate_id(ValidatedIdKind::UaRnokpp, "9000000002"));
        assert!(!validate_id(ValidatedIdKind::UaRnokpp, "9000000003"));
        assert!(!validate_id(ValidatedIdKind::UaRnokpp, "0000000000"));
        assert!(!validate_id(ValidatedIdKind::UaRnokpp, "31847106"));
    }

    #[test]
    fn eu_vat_all_major_checksums_and_27_states() {
        // Major states with checksums
        let valid_cases = [
            ("DE 136.695.976", "DE136695976"),
            ("DE111111125", "DE111111125"),
            ("FR 40 303265045", "FR40303265045"),
            ("FR2A303265045", "FR2A303265045"),
            ("IT 00743110157", "IT00743110157"),
            ("PL 856-734-62-15", "PL8567346215"),
            ("BE 0403.170.701", "BE0403170701"),
            ("NL 004495445B01", "NL004495445B01"),
            ("NL 000099998B57", "NL000099998B57"), // post-2020 Dutch BTW-id (Mod 97-10)
            ("AT U13585627", "ATU13585627"),
            ("DK 13 58 56 28", "DK13585628"),
            ("FI 20774740", "FI20774740"),
            ("PT 501964843", "PT501964843"),
            ("SE 556016068001", "SE556016068001"),
            ("ES B12345674", "ESB12345674"), // valid CIF (digit check)
            ("ES 10000000Z", "ES10000000Z"), // valid individual NIF (10000000 % 23 = 14 -> Z)
            ("ES X1234567L", "ESX1234567L"), // valid NIE (1234567 % 23 = 19 -> L)
            ("ES P1234567D", "ESP1234567D"), // valid CIF requiring letter control (ctrl=4 -> D)
            // Remaining EU member states (structure & checksums)
            ("BG123456789", "BG123456789"),
            ("CY12345678L", "CY12345678L"),
            ("CZ12345678", "CZ12345678"),
            ("EE100000001", "EE100000001"),
            ("EL094014201", "EL094014201"),
            ("HR12345678903", "HR12345678903"),
            ("HU12345678", "HU12345678"),
            ("IE1234567FA", "IE1234567FA"),
            ("IE1+23456A", "IE1+23456A"),
            ("LT123456789", "LT123456789"),
            ("LU12345678", "LU12345678"),
            ("LV12345678901", "LV12345678901"),
            ("MT12345678", "MT12345678"),
            ("RO12345678", "RO12345678"),
            ("SI12345678", "SI12345678"),
            ("SK2022749619", "SK2022749619"),
        ];
        for (input, expected) in valid_cases {
            assert_eq!(
                normalize_and_validate_id(ValidatedIdKind::EuVat, input),
                Some(expected.to_string()),
                "expected valid EU VAT for {input}"
            );
        }

        // Invalid checksums / malformed / unknown country
        let invalid_cases = [
            "DE136695977",    // bad DE check
            "DE011111125",    // DE leading zero invalid
            "FR41303265045",  // bad FR key
            "FRII303265045",  // forbidden I in FR key
            "IT00743110158",  // bad IT Luhn
            "PL8567346216",   // bad PL mod-11
            "BE0403170702",   // bad BE mod-97
            "NL004495446B01", // bad NL mod-11 & mod-97
            "NL004495445B00", // B00 invalid
            "ATU13585628",    // bad AT check
            "AT13585627",     // missing U
            "DK13585629",     // bad DK mod-11
            "FI20774741",     // bad FI mod-11
            "PT501964844",    // bad PT mod-11
            "SE556016068101", // bad SE Luhn
            "SE556016068002", // SE must end in 01
            "SK2022749618",   // SK not divisible by 11
            "ES00000001A",    // bad ES NIF check letter (expected R)
            "ES00000000T",    // all-zero ES NIF
            "ESX1234567M",    // bad ES NIE check letter (expected L)
            "ESB12345678",    // bad ES CIF check digit (expected 4)
            "ESB1234567D",    // ES B-prefix requires digit, not letter
            "ESP12345674",    // ES P-prefix requires letter, not digit
            "XX123456789",    // non-EU prefix
            "DE000000000",    // all zeros
            "ДЕ136695976",    // non-ASCII Cyrillic
        ];
        for input in invalid_cases {
            assert!(!validate_id(ValidatedIdKind::EuVat, input), "expected invalid EU VAT for {input}");
        }
    }

    #[test]
    fn lei_validation() {
        // Real ISO 17442 LEIs (Bloomberg, Apple, Google, JPMorgan)
        assert_eq!(
            normalize_and_validate_id(ValidatedIdKind::Lei, "5493-001K-JTII-GC8Y-1R12"),
            Some("5493001KJTIIGC8Y1R12".to_string())
        );
        assert!(validate_id(ValidatedIdKind::Lei, "hwupkr0mpou8fgxbt394"));
        assert!(validate_id(ValidatedIdKind::Lei, "7LTWFZYICNSX8D621K86"));
        assert!(validate_id(ValidatedIdKind::Lei, "8I5DZWZKVSZI1NUHU748"));

        // Invalid check digits, forbidden ISO 7064 check digits (00/01/99), all zeros, wrong length
        assert!(!validate_id(ValidatedIdKind::Lei, "5493001KJTIIGC8Y1R13"));
        assert!(!validate_id(ValidatedIdKind::Lei, "00000000000000006500")); // mod97==1 but check 00 forbidden
        assert!(!validate_id(ValidatedIdKind::Lei, "00000000000000000000"));
        assert!(!validate_id(ValidatedIdKind::Lei, "00000000000000000098"));
        assert!(!validate_id(ValidatedIdKind::Lei, "5493001KJTIIGC8Y1R1"));
        assert!(!validate_id(ValidatedIdKind::Lei, "5493001KJTIIGC8Y1RAA"));
    }

    #[test]
    fn iban_validation() {
        // Official ISO 13616 / SWIFT IBAN test vectors
        let valid_ibans = [
            ("DE89 3704 0044 0532 0130 00", "DE89370400440532013000"),
            ("GB29 NWBK 6016 1331 9268 19", "GB29NWBK60161331926819"),
            ("FR76-3000-6000-0112-3456-7890-189", "FR7630006000011234567890189"),
            ("KZ86 125K ZT50 0410 0100", "KZ86125KZT5004100100"),
            ("UA21 3223 1300 0002 6007 2335 6600 1", "UA213223130000026007233566001"),
            ("AE07 0331 2345 6789 0123 456", "AE070331234567890123456"),
            ("CH93 0076 2011 6238 5295 7", "CH9300762011623852957"),
            ("NL91 ABNA 0417 1643 00", "NL91ABNA0417164300"),
            ("ES91 2100 0418 4502 0005 1332", "ES9121000418450200051332"),
            ("IT60 X054 2811 1010 0000 0123 456", "IT60X0542811101000000123456"),
            ("PL61 1090 1014 0000 0712 1981 2874", "PL61109010140000071219812874"),
            ("TR33 0006 1005 1978 6457 8413 26", "TR330006100519786457841326"),
            ("GE29 NB00 0000 0101 9049 17", "GE29NB0000000101904917"),
            ("AZ21 NABZ 0000 0000 1370 1000 1944", "AZ21NABZ00000000137010001944"),
            ("BY13 NBRB 3600 9000 0000 2Z00 AB00", "BY13NBRB3600900000002Z00AB00"),
        ];
        for (input, expected) in valid_ibans {
            assert_eq!(
                normalize_and_validate_id(ValidatedIdKind::Iban, input),
                Some(expected.to_string()),
                "expected valid IBAN for {input}"
            );
        }

        // Invalid check digit, forbidden ISO 7064 check digits (00/01/99), wrong length, unknown country
        assert!(!validate_id(ValidatedIdKind::Iban, "DE88370400440532013000"));
        assert!(!validate_id(ValidatedIdKind::Iban, "DE00000000000000000066")); // mod97==1, check 00 forbidden
        assert!(!validate_id(ValidatedIdKind::Iban, "DE01000000000000000048")); // mod97==1, check 01 forbidden
        assert!(!validate_id(ValidatedIdKind::Iban, "DE99000000000000000030")); // mod97==1, check 99 forbidden
        assert!(!validate_id(ValidatedIdKind::Iban, "KZ86125KZT500410010")); // 19 chars instead of 20
        assert!(!validate_id(ValidatedIdKind::Iban, "ZZ89370400440532013000"));
        assert!(!validate_id(ValidatedIdKind::Iban, "DE98000000000000000000"));
        assert!(!validate_id(ValidatedIdKind::Iban, "KZ86125КZT5004100100")); // Cyrillic К
    }

    #[test]
    fn bic_validation_and_canonicalization() {
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::Bic, "hsbkkzkx"), Some("HSBKKZKX".to_string()));
        // 11-char ending in XXX canonicalizes to 8-char primary office code
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::Bic, " HSBK-KZKX-XXX "), Some("HSBKKZKX".to_string()));
        // Specific branch code stays 11 chars
        assert_eq!(normalize_and_validate_id(ValidatedIdKind::Bic, "deutdeff500"), Some("DEUTDEFF500".to_string()));

        // Invalid lengths, digits in bank/country code, non-ASCII
        assert!(!validate_id(ValidatedIdKind::Bic, "HSBKKZK"));
        assert!(!validate_id(ValidatedIdKind::Bic, "HSBKKZKX12"));
        assert!(!validate_id(ValidatedIdKind::Bic, "HSB1KZKX"));
        assert!(!validate_id(ValidatedIdKind::Bic, "HSBK1ZKX"));
        assert!(!validate_id(ValidatedIdKind::Bic, "HSBKКZKX")); // Cyrillic К
    }
}
